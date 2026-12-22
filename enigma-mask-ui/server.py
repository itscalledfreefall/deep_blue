#!/usr/bin/env python3
"""Mask UI for the old enigma program on the repair Pi.

The program watches only the white part of its mask.png (black = ignore).
This server gives two ways to make that mask:
  - ROI mode: draw areas on a camera picture.
  - Picture mode: upload a black/white mask picture.
"Apply" copies the mask of the selected mode to the program's mask.png
and restarts the program. The program reads the mask only at start.

Python 3 standard library only. Do not install packages on this Pi.
Set the login once:  python3 server.py setpass <user>
Run as user enigma:  python3 server.py [host] [port]
Default host is 127.0.0.1. mask-ui.service runs it on the hotspot, port 80.
"""
import getpass
import hashlib
import hmac
import json
import secrets
import os
import shutil
import subprocess
import sys
import time
from base64 import b64decode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path.home()
# Files of the old program. Checked with strings on the Pi: base dir /home/enigma/project/build/.
PROGRAM_MASK = HOME / "project/build/mask.png"
FACTORY_BACKUP = HOME / "project/build/mask.png.factory"
SNAPSHOT = HOME / "maskSablon.png"  # The program writes a camera frame here at start.

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SETTINGS = DATA / "settings.json"
AUTH_FILE = HERE / "auth.json"  # Login (user, salt, hash). Not in git.
PBKDF2_ROUNDS = 200_000
ROI_JSON = DATA / "roi.json"
MASKS = {"roi": DATA / "roi_mask.png", "picture": DATA / "mask_picture.png"}

FILES = {
    "/": (HERE / "index.html", "text/html; charset=utf-8"),
    "/snapshot.png": (SNAPSHOT, "image/png"),
    "/roi_mask.png": (MASKS["roi"], "image/png"),
    "/mask_picture.png": (MASKS["picture"], "image/png"),
}
MAX_BODY = 10 * 1024 * 1024
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
RELAY_PINS = ("23", "24")  # BCM. HIGH = relay off.


def write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def check_png(data):
    if not data.startswith(PNG_MAGIC):
        raise ValueError("Geçersiz PNG dosyası")


def read_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), PBKDF2_ROUNDS).hex()


def set_password(user):
    password = getpass.getpass("Password: ") if sys.stdin.isatty() else sys.stdin.readline().rstrip("\n")
    if not password:
        sys.exit("Empty password")
    salt = secrets.token_hex(16)
    AUTH_FILE.touch(mode=0o600)
    AUTH_FILE.write_text(json.dumps({"user": user, "salt": salt, "hash": password_hash(password, salt)}))
    print(f"Login saved for {user} in {AUTH_FILE}")


def restart_program():
    # The program ignores SIGTERM for minutes, so use SIGKILL.
    # Cron runs startup.sh every minute. startup.sh starts the program again.
    killed = subprocess.run(["pkill", "-9", "-x", "enigma"]).returncode == 0
    if killed:
        time.sleep(1)
        # A killed program keeps the relay pins at their last level. Set them HIGH (off).
        for pin in RELAY_PINS:
            subprocess.run(["raspi-gpio", "set", pin, "op", "dh"])
    return killed


def apply(mode):
    if mode not in MASKS:
        raise ValueError("Bilinmeyen mod")
    if not MASKS[mode].exists():
        raise ValueError("Bu mod için önce bir maske kaydedin")
    if PROGRAM_MASK.exists() and not FACTORY_BACKUP.exists():
        shutil.copy2(PROGRAM_MASK, FACTORY_BACKUP)
    write_atomic(PROGRAM_MASK, MASKS[mode].read_bytes())
    write_atomic(SETTINGS, json.dumps({"mode": mode}).encode())
    if restart_program():
        return "Uygulandı. Program yeniden başlatılıyor, cron 1 dakika içinde açar."
    return "Uygulandı. Program çalışmıyordu. Açıldığında yeni maskeyi okur."


class Handler(BaseHTTPRequestHandler):
    auth = None  # Contents of auth.json, set at start.
    accepted = set()  # Authorization headers already checked. PBKDF2 is slow on the Pi.

    def authorized(self):
        header = self.headers.get("Authorization", "")
        if header in self.accepted:
            return True
        if not header.startswith("Basic "):
            return False
        try:
            user, _, password = b64decode(header[6:]).decode().partition(":")
        except ValueError:
            return False
        ok = hmac.compare_digest(user.encode(), self.auth["user"].encode()) and hmac.compare_digest(
            password_hash(password, self.auth["salt"]), self.auth["hash"])
        if ok:
            self.accepted.add(header)
        return ok

    def ask_login(self):
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Maske Ayarlari"')
        self.send_header("Content-Length", "0")
        self.end_headers()

    def send_body(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code, obj):
        self.send_body(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if not self.authorized():
            return self.ask_login()
        path = self.path.split("?")[0]
        if path == "/api/state":
            return self.send_json(200, {
                "mode": read_json(SETTINGS, {}).get("mode"),
                "polygons": read_json(ROI_JSON, []),
                "saved": {mode: p.exists() for mode, p in MASKS.items()},
            })
        if path in FILES and FILES[path][0].exists():
            file, content_type = FILES[path]
            return self.send_body(200, file.read_bytes(), content_type)
        self.send_error(404)

    def do_POST(self):
        if not self.authorized():
            return self.ask_login()
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY:
            return self.send_json(413, {"error": "Dosya çok büyük"})
        body = self.rfile.read(length)
        try:
            if self.path == "/api/roi":
                req = json.loads(body)
                png = b64decode(req["png"].split(",", 1)[1])
                check_png(png)
                write_atomic(MASKS["roi"], png)
                write_atomic(ROI_JSON, json.dumps(req["polygons"]).encode())
                message = "ROI kaydedildi. Kullanmak için ROI modunu seçip Uygula'ya basın."
            elif self.path == "/api/picture":
                check_png(body)
                write_atomic(MASKS["picture"], body)
                message = "Maske resmi kaydedildi. Kullanmak için Maske Resmi modunu seçip Uygula'ya basın."
            elif self.path == "/api/apply":
                message = apply(json.loads(body)["mode"])
            else:
                return self.send_error(404)
        except (ValueError, KeyError, IndexError, TypeError) as e:
            return self.send_json(400, {"error": str(e)})
        self.send_json(200, {"message": message})


if __name__ == "__main__":
    if sys.argv[1:2] == ["setpass"] and len(sys.argv) == 3:
        set_password(sys.argv[2])
        sys.exit()
    if not AUTH_FILE.exists():
        sys.exit("No login yet. Run: python3 server.py setpass <user>")
    Handler.auth = json.loads(AUTH_FILE.read_text())
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
    DATA.mkdir(exist_ok=True)
    print(f"Mask UI: http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
