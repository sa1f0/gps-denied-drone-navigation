# Connecting to the Pi at home and at the lab

## What each computer does

The Pi runs the camera and navigation software. Your Windows laptop is its keyboard, screen and development terminal over SSH. The flight controller connects to the Pi by a data-capable USB cable when bench testing begins. The laptop does not have to carry camera data through the flight controller.

Hardware: personal Pi 5, Ubuntu 24.04.4 LTS ARM64, standard Camera Module 3 (not the lab's NoIR camera). Username `pi`, hostname `raspberrypi`. Home Wi-Fi address observed on 7 November 2026: `192.168.1.50`; it can change on any network.

## Connect now from Windows

Open PowerShell, then:

```powershell
ssh pi@raspberrypi.local
```

Enter the Pi password locally when requested. Once logged in, `pi@raspberrypi:~$` means commands run on the Pi. `exit` returns to Windows.

On the development desktop, the dedicated key is `%USERPROFILE%\.ssh\x500_pi`. Its public key was installed for `pi`. The private key stays on that desktop. A different laptop does not automatically have it: use your Pi password or create a separate laptop key. Do not put private keys in the project, ZIP files or chat.

## Use your phone's hotspot

1. Turn on the phone hotspot and connect the Windows laptop to it.
2. While you still have local keyboard/screen access to the Pi, connect the Pi to the same hotspot through Ubuntu's Wi-Fi menu. Save that connection for future use. Do not switch the Pi away from your current Wi-Fi during remote development without a recovery path: SSH will disconnect.
3. In the Pi's local terminal, run `hostname -I` and note its new IPv4 address.
4. On the laptop, run `ssh pi@NEW_ADDRESS`, replacing `NEW_ADDRESS` with that actual address. The home address usually will not apply.
5. If asked about the host key, verify that it belongs to your Pi. You can display its fingerprint locally on the Pi using `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`. Do not blindly remove a host-key warning.

If NetworkManager is available, the alternative on the Pi is:

```bash
nmcli --ask device wifi connect "YOUR HOTSPOT NAME"
```

Enter the hotspot password locally at the prompt. Do not paste it into a command or chat. If `raspberrypi.local` resolves on the hotspot, `ssh pi@raspberrypi.local` also works; otherwise use the IPv4 address. Some hotspots isolate connected clients, in which case SSH between the devices will fail even though both have internet. Use a network that permits device-to-device traffic, such as a small travel router or a shared Ethernet network. No internet port forwarding is needed.

Once the hotspot profile is saved, the normal routine is: enable hotspot, power Pi, connect laptop, SSH. An occasional IP lookup may still be needed. This network arrangement has not been tested yet.

## Tomorrow: first flight-controller connection

Complete the aircraft setup and manual-flight checks separately. For this companion bench check, remove the propellers and use documented power arrangements.

1. Power the Pi from its appropriate supply, connect your laptop by SSH, and keep a second terminal available.
2. Connect the flight controller with a known data-capable USB cable.
3. On the Pi, list its stable device names:

```bash
ls -l /dev/serial/by-id/
```

4. Use the actual device path in `config/companion.json`, in the form `serial:///dev/serial/by-id/ACTUAL_DEVICE:115200`. The speed must match the connection/firmware requirements. Do not copy a guessed device name.
5. If access is denied, inspect the device's group and `id`. An administrator may need to add `pi` to the appropriate group (commonly `dialout`), followed by a new login. Do not make the serial port world-writable.
6. From the deployed project folder, run the diagnostic only:

```bash
.venv/bin/python -m localnav.companion doctor --seconds 10
```

This diagnostic requests telemetry and reads parameters; it does not arm, guide, change EKF sources or inject vision navigation. It records a report under the configured output folder. It still requires a verified serial link and installed MAVSDK runtime. Camera and USB-connected flight-controller operation must each be proven on the real hardware.

First collect firmware identity, attitude, pressure and health information. Then compare stationary barometer readings, known height changes, and behavior with Pi recording enabled. A camera-only recording is not VIO: synchronized IMU data and calibrated camera-to-IMU geometry remain required.

## Sources

- Ubuntu OpenSSH: https://ubuntu.com/server/docs/how-to/security/openssh-server/
- Ubuntu Raspberry Pi camera support: https://documentation.ubuntu.com/hardware-support/boards/how-to/special_hardware/rpi-camera/
- Raspberry Pi camera software: https://www.raspberrypi.com/documentation/accessories/camera-software.html
- NetworkManager CLI: https://networkmanager.pages.freedesktop.org/NetworkManager/NetworkManager/nmcli.html
