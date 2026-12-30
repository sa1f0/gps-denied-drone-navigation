# X500 Station: the flight app

A Windows app for the X500. It shows live telemetry, tunes the camera, explains and sets up the flight modes, and flies short missions. The app runs on your laptop and talks over Wi-Fi to the Raspberry Pi on the drone. The Pi talks to the Pixhawk.

All pictures here come from the demo, so their numbers are made up. Changing modes and settings, every mission and the stick takeover were tested [in simulation](../optical_flow_hold.md#the-x500-station-pi-program-flown-in-gazebo) with this app's Pi program. The app has not flown the real drone yet.

1. [Put it on your laptop](#1-put-it-on-your-laptop)
2. [Connect](#2-connect)
3. [Set up the camera](#3-set-up-the-camera)
4. [Flight modes](#4-flight-modes)
5. [Fly a mission](#5-fly-a-mission)
6. [Get the recordings](#6-get-the-recordings)
7. [Before the first vision hold](#before-the-first-vision-hold)

## 1. Put it on your laptop

The laptop needs Windows 10 or 11. It doesn't need Python.

1. On the PC that has this project, [build the app](#build-the-app). This makes `output/x500_station_build/X500 Station for laptop.zip`.
2. Copy the zip to the laptop and extract it. Keep the whole folder together.
3. Open `X500 Station.exe`. The app isn't signed, so Windows may warn you the first time. Choose **More info → Run anyway**.

To look around with nothing connected, open the demo from PowerShell in that folder:

```powershell
& ".\X500 Station.exe" --demo
```

## 2. Connect

![The Setup page](../images/station_setup.png)

1. Put the laptop and the Pi on the same network. University Wi-Fi often stops devices from seeing each other. A phone or laptop hotspot that the Pi already knows avoids that.
2. On **Setup**, enter the Pi's address, your username on it and the project folder.
3. **SSH key file** can stay empty. The app then asks for the Pi's password and doesn't save it.
4. Press **Connect**. The first time, it shows the Pi's fingerprint. Accept it only if this is your Pi.

The app copies its own program to the Pi and finds the Pixhawk's USB cable by itself. The other settings on this page describe where the camera and height sensor sit. Vision needs them to be right.

## 3. Set up the camera

![The Camera page](../images/station_camera.png)

1. Press **Start camera** and point it at ground with some detail.
2. Press **Focus once and lock**. For flying, do this at flying height.
3. Untick **Automatic** exposure and use about 2 ms in daylight. Raise the gain if the picture is dark.
4. Aim for 200 or more **trackable points**.
5. Test it: enter the camera's height, press **Start tracking** and slide the camera sideways, keeping it level. The orange line follows the movement.

**Record without flying:** propellers off, Pi and Pixhawk connected. Tick **Record**, then press **Start tracking**. The drone doesn't have to be armed. [How to carry it and turn it into a map](../guides/mapping.md#without-flying).

## 4. Flight modes

![The Modes page](../images/station_modes.png)

Choose a mode on the left to see what it does, what to watch out for, and its settings.

| Mode | What it does | Needs GPS |
|---|---|---|
| Stabilize | Levels itself. You control the power and everything else | No |
| Alt Hold | Holds its height. You steer | No |
| Loiter | Holds its position when you let go of the sticks | Yes |
| PosHold | Like Loiter, with a more direct feel | Yes |
| Guided | The Pi flies. Every mission in this app needs it | Yes |
| Brake | Stops and stays there | Yes |
| Land | Comes straight down | No |
| Return to launch | Climbs, flies back in a straight line, lands | Yes |
| Smart return | Flies back along its own path | Yes |
| Circle | Flies a circle | Yes |
| Guided, no GPS | For a computer that controls the tilt. Unused here | No |

### Change a setting

1. Change the number. It turns yellow and appears under **Changes to save**.
2. Press **Save to the Pixhawk** and check the list it shows.

The app reads each value back to make sure it was saved. The old values are kept on the Pi in `output/pixhawk_settings/`. Settings stay on the Pixhawk after you close the app, so test each change with a short, low flight.

The Pi accepts only the settings on this page, inside safe limits, and only while the drone is disarmed. Everything else on the Pixhawk still needs a program such as QGroundControl.

### Keep your own defaults

Under **My defaults**, press **Keep current** when the drone flies the way you like. The app remembers this page's settings and the mode switch on your laptop, and tells you when the Pixhawk no longer matches.

**Go back** fills in your defaults as changes. Nothing is written until you press **Save to the Pixhawk**. It is not a full backup of the Pixhawk: use QGroundControl or Mission Planner to save every parameter to a file.

### Set up the mode switch

The right side shows what each position of the transmitter's mode switch does. A 3-position switch normally uses the Pixhawk's modes 1, 4 and 6, so the app shows those three. Flip the switch and check that the right position lights up. If it lands on another one, that one appears too.

A useful setup for this project:

| Position | Mode | Why |
|---|---|---|
| 1 | Alt Hold | Safe way out when GPS or vision goes wrong |
| 2 | Loiter | Easy flying by hand |
| 3 | Guided | Lets the Pi fly |

The app won't save a switch that has no mode you can fly by hand.

**Use this mode** and **Set mode** only work while the drone is disarmed. In the air, use the transmitter. If the switch moves, the Pixhawk follows the switch.

## 5. Fly a mission

![Ready to fly](../images/station_ready.png)

1. On **Fly**, choose a mission and its height, distance and time.
2. Get every line under **Before you fly** ticked.
3. Press **Prepare flight**. The Pi checks the drone again.
4. Put the throttle stick **all the way down**. The Pixhawk won't arm otherwise.
5. Drag the slider to arm and take off.
6. Raise the throttle stick to the **middle** while the drone climbs, and leave it there. The mission waits for this. After 15 seconds without it, the drone lands.

![The launch slider](../images/station_launch.png)

| Mission | What it does | You can set |
|---|---|---|
| Hover | Takes off, hovers on GPS, lands | Height, time |
| Out and back | Flies forward and returns on GPS, lands | Height, distance |
| Square | Flies a 2 × 2 m square on GPS, lands | Height |
| Vision hold | Flies out on GPS, compares vision with GPS for 5 s, holds on vision, returns to GPS, lands | Height, distance, time |

![A vision hold in the air](../images/station_hold.png)

- **LAND** ends any mission. A vision hold goes back to GPS first.
- **Taking over: move any stick.** A move of 15% on roll, pitch, yaw or throttle ends the mission and gives you the drone in Alt Hold. This also works while a mission is landing, except that lowering the throttle then counts as normal.
- **Why the throttle must be in the middle:** Alt Hold uses it to climb and descend. If you take over with the throttle down, for example during the climb, the drone descends at once.
- **The Pi does the stick takeover.** If the Pi stops or its cable comes loose, the sticks can't end Guided mode. Then **use the mode switch**, which always works because it goes straight to the Pixhawk. Keep a thumb near it.
- **Laptop disconnects:** the Pi finishes the mission and lands.
- **Pi stops during a vision hold:** in simulation the Pixhawk took about 8 s to notice, and the drone drifted 3.7 m before it landed. **The pilot must take over at once.** Keep at least 5 m clear on every side.

## 6. Get the recordings

![The Logs page](../images/station_logs.png)

Every mission is recorded on the Pi if the camera is on. On **Logs**, choose a recording and press **Copy to this PC**. Replay it with `tools/flow/flow_bench.py`.

## Before the first vision hold

- **Height sensor:** in our real flight it answered 99% of the time below 0.6 m, but only 27% between 1.0 and 1.2 m and less above that. The vision hold flies at 1.5 m or higher, so this must be fixed or the sensor replaced first. [The measurements](../results/pi_and_real_flight.md).
- Calibration file made at flight focus and image size, saved on the Pi as `calibration/camera.json`. The [3D-printed tiles](tag_tiles.md) make one.
- Camera and height sensor positions measured and entered in **Setup**.
- Vision parameters set on the Pixhawk (see `config/flow_hold_sitl.parm`). They have not been applied. The app checks them and refuses to start a vision hold if they are wrong.
- With `VISO_TYPE` set to 1, the Pixhawk **won't arm in any mode unless the Pi is running and connected in this app**. Set it back to 0 to fly without the Pi.
- A carried, props-off pass over the printed sheets that passes the 0.5 m limit.

## Build the app

```powershell
& "$HOME\venvs\x500_station\Scripts\python.exe" tools/packaging/package_x500_station.py
```

Use a python.org Python with PySide6-Essentials, paramiko, opencv-python-headless, numpy, pillow and pyinstaller. Anaconda's Python can't load the current Qt.

To run from source instead, make the Pi files once, then start the app:

```powershell
& "$HOME\venvs\x500_station\Scripts\python.exe" tools/packaging/package_x500_station.py --payload-only
```

```powershell
& "$HOME\venvs\x500_station\Scripts\python.exe" tools/station/x500_station.py
```

## Files

| Part | File |
|---|---|
| App | `tools/station/x500_station.py`, `tools/station/station_ui/` |
| Pi program | `tools/station/flow_station_agent.py`, `localnav/flow_station.py` |
| Flight modes and their settings | `localnav/flight_modes.py`, `tools/station/station_ui/modes.py` |
| Missions | `localnav/flow_mission.py` |
| Camera | `localnav/live_camera.py` |
| Gazebo test of the Pi program | `scripts/run_flow_station_sitl.py` |
