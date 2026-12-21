# Mask UI for the old enigma program

A small web page to set the detection area of the old program on the repair Pi.
The program itself is not changed. It only reads `mask.png` (black = ignore, white = watch).

- **ROI Çiz:** draw areas on the camera picture (`~/maskSablon.png`). Save makes a black/white mask.
- **Maske Resmi:** upload a black/white mask picture. It is resized to the camera frame size.
- **Mod + Uygula:** copies the mask of the selected mode to `~/project/build/mask.png`,
  then kills the program. Cron starts it again within 1 minute. It reads the new mask at start.
  The first Apply keeps the factory mask as `mask.png.factory`.

Only the Python 3 standard library is used. Nothing to install.

## Before the first test

Make sure the program reads the paths in `server.py`:

```sh
strings ~/project/build/enigma | grep -i -E 'mask|sablon'
```

If the paths are different, change `PROGRAM_MASK` and `SNAPSHOT` at the top of `server.py`.

## Run

From the PC, copy the folder to the Pi (only this folder, not the whole repo):

```sh
scp -r enigma-mask-ui enigma@<pi-ip>:~/mask-ui
```

On the Pi, as user `enigma`:

```sh
python3 ~/mask-ui/server.py
```

It listens on `127.0.0.1:8080` only. Open it from the PC through an SSH tunnel:

```sh
ssh -N -L 8080:127.0.0.1:8080 enigma@<pi-ip>
# then open http://localhost:8080
```

`python3 server.py 0.0.0.0 8080` opens it to the network. There is no login.
Anyone on that network can then change the detection area.

## Undo

```sh
cp ~/project/build/mask.png.factory ~/project/build/mask.png
pkill -9 -x enigma; raspi-gpio set 23 op dh; raspi-gpio set 24 op dh
```
