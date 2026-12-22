# Mask UI for the old enigma program

A small web page to set the detection area of the old program on the repair Pi.
The program itself is not changed. It only reads `mask.png` (black = ignore, white = watch).

- **ROI Çiz:** draw areas on the camera picture (`~/maskSablon.png`). Save makes a black/white mask.
- **Maske Resmi:** upload a black/white mask picture. It is resized to the camera frame size.
- **Mod + Uygula:** copies the mask of the selected mode to `~/project/build/mask.png`,
  then kills the program. Cron starts it again within 1 minute. It reads the new mask at start.
  The first Apply keeps the factory mask as `mask.png.factory`.

Only the Python 3 standard library is used. Nothing to install.

## Install on the Pi

From the PC, copy the folder (only this folder, not the whole repo):

```sh
scp -r enigma-mask-ui enigma@192.168.4.1:~/mask-ui
```

On the Pi, set the login once. The password is stored as a salted hash in `auth.json` (not in git):

```sh
python3 ~/mask-ui/server.py setpass <user>
```

Start it at every boot on the hotspot address, port 80:

```sh
sudo cp ~/mask-ui/mask-ui.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now mask-ui
```

Open `192.168.4.1` from a device on the `enigma` hotspot. The browser asks for the login.

For a quick manual run instead: `python3 ~/mask-ui/server.py 127.0.0.1 8080` and an SSH tunnel.

## Undo

Remove the service: `sudo systemctl disable --now mask-ui && sudo rm /etc/systemd/system/mask-ui.service`

Put the factory mask back:

```sh
cp ~/project/build/mask.png.factory ~/project/build/mask.png
pkill -9 -x enigma; raspi-gpio set 23 op dh; raspi-gpio set 24 op dh
```
