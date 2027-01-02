# X500 Station: the flight app

A Windows app for the X500. It shows live telemetry, tunes the camera, draws a map, explains and sets up the flight modes, flies short missions and reports on each flight. The app runs on your laptop and talks over Wi-Fi to the Raspberry Pi on the drone. The Pi talks to the Pixhawk.

All pictures here come from the demo, so their numbers are made up. Changing modes and settings, every mission and the stick takeover were tested [in simulation](../optical_flow_hold.md#the-x500-station-pi-program-flown-in-gazebo) with this app's Pi program. The app has not flown the real drone yet.

1. [Put it on your laptop](#1-put-it-on-your-laptop)
2. [Connect](#2-connect)
3. [Set up the camera](#3-set-up-the-camera)
4. [Draw a map](#4-draw-a-map)
5. [Flight modes](#5-flight-modes)
6. [Check the drone](#6-check-the-drone)
7. [Fly a mission](#7-fly-a-mission)
8. [Read the flight report](#8-read-the-flight-report)
9. [Get the recordings](#9-get-the-recordings)
10. [Before the first vision hold](#before-the-first-vision-hold)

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

### Update and set up the Pixhawk

![The update card on the Setup page](../images/station_update.png)

This installs the ArduCopter version our simulated flights used (4.7.3), and the settings this project needs.

> **Take the propellers off and unplug the flight battery first.** The Pixhawk runs from its USB cable to the Pi. This has been tested with the official firmware file, but against a made-up bootloader and a simulated Pixhawk, **not yet on a real one**.

1. Press **See what it needs**. This only reads. It shows the firmware version and every setting it would change, with the old and new value.
2. Tick the parts you want:

| Part | What it does |
|---|---|
| Firmware | Installs the official ArduCopter 4.7.3 for the Pixhawk 6X |
| Safety settings | Frame and GPS as on the X500, all checks before arming, and what to do when the transmitter or position is lost. If you chose another action for a lost transmitter or position, it stays |
| Stick takeover | Copies [the script](stick_takeover.md) to the SD card and switches scripts on |
| Flying on vision | Position from the camera. It isn't ticked at first: with it on, the Pixhawk won't arm unless the Pi is running and connected in this app |

3. Press **Start…** and confirm. The Pi needs internet the first time, to get the firmware.
4. Afterwards, press **Check everything** on the Check page. Before anything else, fly a short GPS hover.

**What it checks:** the file must be the exact tested build for this board. After writing, the Pixhawk's own checksum must match. After the restart, the version and every written setting are read back.

**What it leaves alone:** the height sensor, battery, motors and all calibrations. It can't know those.

**If it stops halfway:** the Pixhawk's bootloader is never overwritten, so it still answers. Connect again, press **See what it needs** and start again. Every setting from before is kept on the Pi in `output/pixhawk_settings/`. If the laptop disconnects, the Pi finishes by itself.

## 3. Set up the camera

![The Camera page](../images/station_camera.png)

1. Press **Start camera** and point it at ground with some detail.
2. Press **Focus once and lock**. For flying, do this at flying height.
3. Untick **Automatic** exposure and use about 2 ms in daylight. Raise the gain if the picture is dark.
4. Aim for 200 or more **trackable points**.
5. Test it: enter the camera's height, press **Start tracking** and slide the camera sideways, keeping it level. The orange line follows the movement.

**Record without flying:** use [Record by hand](#record-by-hand) on the **Debug** page.

### Level the gimbal

For a gimbal of two servos that the Pixhawk moves. **Level the gimbal…** on the **Camera** page sets it up and levels it. It has run on the real ArduCopter 4.7.3 program in simulation, never with real servos.

![The gimbal window](../images/station_gimbal.png)

1. Take the propellers off. Power the servos from their own 5 V supply that shares the Pixhawk's ground. The Pixhawk's outputs give no power.
2. Choose the output of each servo and press **Save and restart the Pixhawk…**. The old settings are kept on the Pi.
3. Put a phone on the floor under the camera, screen off. Its level app should say the floor is flat there.
4. Find the camera's own lens in the black glass, and press **−** and **+** until it is in the middle of the cross. The camera then looks straight down, at any height. The rings are 1°, 2° and 5°.
5. Lean the drone by hand, about 15° each way. The lens must stay near the cross. If not, the window says what to change.
6. Press **It stays level: use it for vision**. This ticks **A gimbal keeps the camera pointing straight down** in **Setup**, so vision stops correcting for the drone's own lean. **Untick it for a fixed camera.**

**Why the app sets the angles too:** ArduPilot's lowest pitch is −90° at first, which is straight down. The servo would stop there, and the camera could only lean back one way. The app allows 30° to each side.

**What to expect:** servos follow with a small delay and have some play. Recordings now also keep what each servo was told, so the next flight can show how much that is.

### Calibrate the lens

![Calibrating the lens](../images/station_lens.png)

Every lens bends the picture a little. This measures how much, using a chessboard on your laptop's screen. No printer needed.

1. Lock the focus where the board on the screen is sharp. The program corrects for the focus you fly with.
2. On **Camera**, press **Calibrate the lens…** and turn the screen's brightness up.
3. Hold the camera 0.4 to 1 m from the screen and follow the green text. Hold still at each place. It takes a photo by itself.
4. After 16 photos press **Finish**. It passes only if all three checks pass.
5. Press **Save on the Pi and use it**. The window closes and the app says it was saved. An older calibration is kept beside the new one.

**If the Pi or the link stops halfway,** connect again, start the camera with the same focus and press **Calibrate the lens…**. It carries on with the photos it had, for up to 12 hours. **Start again** throws them away.

Do it again if you change the picture size or the lens.

Done once with the real camera: corners fit to 0.19 pixels ([what we found](../guides/camera_geometry.md)).

## 4. Draw a map

![The Map page](../images/station_map.png)

1. Start the camera, then press **Start map** on the **Map** page. The Pixhawk is optional.
2. Point the camera **straight down** and move over the ground. The yellow frame is what the camera sees now.
3. Cross your own path now and then. Each crossing corrects the map.
4. If it says it is lost, go back to a place already on the map.
5. **Save map…** stores the picture on the Pi and on your laptop.

With a Pixhawk connected it uses its tilt, heading and height, so the map is in metres and north is up. Without one, it assumes the camera stays level at the height you entered.

The map never steers the drone, and it stops when you prepare a mission. [How well it works](../results/slam.md).

## 5. Flight modes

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

## 6. Check the drone

![The Check page](../images/station_check.png)

One button looks at everything at once. In simulation it took 4 seconds and read all 1,410 Pixhawk settings. It only reads: nothing is armed, moved or changed.

1. Put the drone on flat ground, switch the transmitter on, start the camera and let go of the sticks.
2. On **Check**, press **Check everything** and don't touch the drone until it is done.
3. Solve every **red** line. Read the **yellow** and **grey** ones and decide. What to do stands under each line.

| Part | What it looks at |
|---|---|
| Pi | Temperature, free space, low voltage now or since it started |
| Camera | Pictures per second, fixed focus, enough detail, lens calibration |
| Pixhawk | Cable, firmware version, its own checks before arming, with its reasons |
| Sensors | Gyroscopes, accelerometers, compass, barometer, GPS, position filter, flight log, height sensor |
| At rest | Level, and whether angles, height and position stay still |
| Transmitter | Signal, calibration, sticks at rest, a mode you fly by hand on the switch |
| Settings | Frame, failsafes, calibrations, vision, stick takeover, and every setting against your saved good state |

**Test the Pixhawk** does all of this, then the movements below, and saves a report and a copy of every setting on your laptop. Use it at the desk, without propellers: [bench test](bench_test.md).

**Your good state:** after a flight where everything was right, press **Save these settings as good**. From then on, each check lists every setting that has changed since, even ones changed in QGroundControl. The list stays on the Pi in `output/pixhawk_settings/known_good.json`. Values that change by themselves, such as flight time, are left out.

**Move it by hand:** propellers off, then press **Start**. Move each stick to both ends, the mode switch through its three positions, tilt the drone right and nose down, turn it right and lift it half a metre. Each line ticks itself once the Pixhawk has seen it, and only in the right direction. This finds a sensor or a stick that is connected the wrong way round.

**Firmware shows red on 4.7.2.** That version has a [throttle fault](preflight_card.md). [Update to 4.7.3](#update-and-set-up-the-pixhawk), which [passed all 35 simulated flights](../optical_flow_hold.md#again-on-arducopter-473). The app flies on vision only with 4.7.3. GPS missions are allowed on every version, but don't fly on one that shows red.

It can't check motors, propellers, screws or the battery's health. The [Debug page](#find-out-what-stops-a-takeoff) turns the motors. Use the [preflight card](preflight_card.md) for the rest.

### Find out what stops a takeoff

![The Debug page](../images/station_debug.png)

**Debug** shows live what still stops the drone from arming in Guided. Every red line says what to do. These are the same limits a mission uses, so a mission can't start while one is red. Reading them changes nothing.

| Line | Green when |
|---|---|
| Guided mode | The Pixhawk is in Guided |
| GPS lock, GPS quality | 3D fix, and the spread of the satellites (HDOP) is within the Pixhawk's own limit. The page also shows how long the lock took and how often it was lost |
| Position estimate, home position | The Pixhawk knows where it is. If not, it says which part is missing |
| Pixhawk's own checks | Passed. If not, its reasons stand there in its own words |
| On the ground, stands still | It reads less than 0.5 m and 0.35 m/s |
| Transmitter, throttle, other sticks | Connected, throttle all the way down, the rest centred |
| Battery | Yellow under 15.2 V, or if the Pixhawk can't measure it |
| Losing the transmitter is noticed | You switched it off for a few seconds and the Pixhawk saw it |

### Turn the motors

**Propellers off, flight battery plugged in, drone on the ground.** Tick the box first.

- **One motor:** press its place on the drone. It turns for 0.8 s at 8% power, without GPS and in any mode. The page says which way it should turn. Check that the right motor turned, and the right way round.
- **Arm in Guided for 4 seconds:** works once nothing on the left is red. It looks for 5 seconds whether the drone stands still, then you press **Arm now**. It arms the same way as a mission, all four motors turn slowly, and it disarms.

**Stop** or moving any stick or switch ends the armed test and disarms. So does closing the app or losing the Wi-Fi. If the Pi itself stops, the Pixhawk disarms by itself after `DISARM_DELAY`, normally 10 seconds. If the page ever says that the drone may still be armed, disarm it with the transmitter.

Tested [in simulation](../optical_flow_hold.md#the-x500-station-pi-program-flown-in-gazebo) with the real firmware, not yet on the real drone.

## 7. Fly a mission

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
| Vision line | Takes off, compares vision with GPS for 5 s, flies straight ahead on the camera, hovers, returns to GPS, lands there | Height, distance, time at the end |
| Vision square | The same, around a square that ends where it began. Each side is the distance you set | Height, distance, time at the end |
| Find crosshair | Takes off in the middle of an area, searches it on vision, hovers over the crosshair, lands there | Height, area, time over the crosshair, whole area first |

![A vision hold in the air](../images/station_hold.png)

### Fly a line or a square on the camera

![A vision square in the air](../images/station_route.png)

GPS is used to take off and land, and not in between. The drone flies 0.5 m/s, waits 3 s at each corner and keeps its nose pointing the same way. The square goes forward, right, back and left, so keep that side free, and at least 8 m more on every side.

**To measure a real flight:** put tape on the ground under the drone before takeoff and where the line should end, straight ahead of the nose. Fly the line, and measure from the tape to the middle of the drone after it has landed. Repeat it five times. Landing is on GPS, which adds its own error, so also film the drone over the end tape.

**Only flown in simulation.** [Results](../optical_flow_hold.md#routes-on-the-camera).

### Find a crosshair

![A search in the air](../images/station_search.png)

The drone starts in the **middle** of the area. It compares vision with GPS, then flies the dashed lanes on the camera alone. When it has seen the crosshair five times in the same place, it flies there, hovers, goes back to GPS and lands. If there is none, it says so and lands.

- **Area:** 3 to 8 m on each side. Keep at least 8 m free around it.
- **Whole area first:** it finishes the map before flying to the crosshair.
- SLAM is always on. If it stops in the air, the search continues on optical flow.
- Afterwards the **Map** page shows the ground it saw, the path and the crosshair. It is saved as `search_map.jpg` in the recording.
- LAND and the sticks work as in every mission.

**Only flown in simulation.** [How it works, the results, and how to make the crosshair](../simulation/crosshair_search.md).

### Correct the drift with SLAM

Tick **SLAM** beside **Prepare flight**. It is off unless you tick it, and the same switch is on the **Camera** page.

| Where | What SLAM does |
|---|---|
| Vision hold, Vision line, Vision square, Find crosshair | Draws a map during the flight. When it recognises the ground, it slowly moves the position back to where it should be |
| Hover, Out and back, Square | Only watches. The drone flies on GPS, and the recording shows how SLAM would have done |
| Start tracking, on the Camera page | The same without flying, so you can carry the drone by hand |

- SLAM loads before the launch slider appears. If it can't, nothing is launched and the app says so.
- If it stops in the air, the drone continues on optical flow alone and the app tells you.
- After the flight, the map is in the recording's folder as `slam_map.jpg`.
- **It has not flown on the real drone.** In simulation it was safe, but [no better than flow alone](../results/slam.md#correcting-the-drone-in-flight-in-simulation). It can't correct a wrong heading or height.

Try it in this order: by hand with the propellers off, then a GPS mission where it only watches, and a vision hold last.

- **LAND** ends any mission. A vision hold goes back to GPS first.
- **Taking over: move any stick.** A move of 15% on roll, pitch, yaw or throttle ends the mission and gives you the drone in Alt Hold. This also works while a mission is landing, except that lowering the throttle then counts as normal. Outside missions it works in every mode where a computer flies, such as Return to launch. [All modes](stick_takeover.md#what-it-does).
- **Why the throttle must be in the middle:** Alt Hold uses it to climb and descend. If you take over with the throttle down, for example during the climb, the drone descends at once.
- **The Pi does the stick takeover.** If the Pi stops or its cable comes loose, the sticks can't end Guided or Return. Then **use the mode switch**, which goes straight to the Pixhawk. Keep a thumb near it. A [small script for the Pixhawk](stick_takeover.md) closes this gap, so far tested only in simulation.
- **Laptop disconnects:** the Pi finishes the mission and lands.
- **Pi stops during a vision hold:** in simulation the Pixhawk took about 8 s to notice, and the drone drifted 3.7 m, and 5.3 m another time, before it landed. **The pilot must take over at once.** Keep at least 8 m clear on every side.

## 8. Read the flight report

![The Report page](../images/station_report.png)

After each mission, open **Report**: the newest flight is already there. For an older one, choose it and press **Show report**. It shows:

- the path by the Pixhawk and by the camera, and how far apart they were
- how long it held on vision and how far it moved
- how often the height sensor answered, and its longest gap
- battery, satellites and the Pixhawk's warnings

GPS itself drifts by a metre or more, so a large difference isn't always the camera's fault.

## 9. Get the recordings

![The Logs page](../images/station_logs.png)

Every mission is recorded on the Pi if the camera is on. On **Logs**, choose a recording and press **Copy to this PC**. Replay it with `tools/flow/flow_bench.py`. Copying also makes `video.mp4` from the pictures.

### Record by hand

To collect data without a flight permit: **propellers off**, then carry the drone.

1. On **Camera**, start the camera and fix the focus for the height you will hold it at.
2. Connect the Pixhawk too. Without it you only get pictures, with no tilt, heading, height or GPS.
3. On **Debug**, press **Start recording**. Nothing is armed.
4. Hold the drone level, camera down, and walk slowly. [How to carry it and turn it into a map](../guides/mapping.md#without-flying).
5. Press **Stop and save**, then **Copy it to this PC**. It goes to `Documents\X500 Station\Recordings`.

The page shows how long it has recorded and how many minutes still fit on the Pi. It stops and saves by itself before the card is full. If you recorded outdoors with the Pixhawk, **Report** compares the camera's path with GPS.

## Before the first vision hold

- **Height sensor:** in our real flight it was right below 0.6 m. At 1.4 to 1.6 m it answered only 36% of the time, and read about 0.6 m too low. So leave **Height from air pressure and the rangefinder together** switched on in **Setup**. It needs the height sensor only near the ground, so **always take off from the ground with vision running**. It has flown in simulation only: holds passed, and [20 m routes were up to 1 m off](../optical_flow_hold.md#height-from-air-pressure). The drone itself also rises and sinks with the air pressure, by up to 0.5 m in those flights, so leave room below. [The measurements](../results/pi_and_real_flight.md#height-from-air-pressure).
- **Which way the camera faces.** In our November recording it was mounted backwards. Set **Camera turned clockwise** in **Setup** to 180 if the top of the picture shows what is behind the drone.
- Calibration file made at the image size you fly with, saved on the Pi as `calibration/camera.json`. [Calibrate the lens](#calibrate-the-lens) makes one, and so do the [3D-printed tiles](tag_tiles.md).
- Camera and height sensor positions measured and entered in **Setup**.
- Vision parameters set on the Pixhawk, with **Flying on vision** in [Update and set up the Pixhawk](#update-and-set-up-the-pixhawk). They have not been applied. The app checks them and refuses to start a vision hold if they are wrong.
- With `VISO_TYPE` set to 1, the Pixhawk **won't arm in any mode unless the Pi is running and connected in this app**. Set it back to 0 to fly without the Pi.
- A carried, props-off pass over the printed sheets that passes the 0.5 m limit.

## Build the app

```powershell
& "$HOME\venvs\x500_station\Scripts\python.exe" tools/packaging/package_x500_station.py
```

If the app is open, Windows won't let it be replaced. Close it, or add `--dist dist_new`.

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
| Missions | `localnav/flow_mission.py`, `localnav/crosshair_search.py` |
| Check page and bench test | `localnav/quick_check.py`, `tools/station/station_ui/check_page.py`, `bench_report.py` |
| Debug page | `localnav/takeoff_debug.py`, `localnav/guided_bench.py`, `tools/station/station_ui/debug_page.py`, `video.py` |
| Updating and setting up the Pixhawk | `localnav/pixhawk_setup.py`, `tools/station/station_ui/pixhawk_setup_card.py` |
| Gimbal | `localnav/gimbal.py`, `tools/station/station_ui/gimbal_window.py`, tested by `scripts/run_gimbal_sitl.py` |
| SLAM in flight | `localnav/slam_runtime.py` |
| Map | `localnav/station_map.py`, `localnav/slam_tracker.py`, `localnav/slam_map.py` |
| Lens calibration, flight report | `localnav/lens_calibration.py`, `localnav/flight_report.py` |
| Stick takeover on the Pixhawk | `tools/pixhawk/stick_takeover.lua` |
| Camera | `localnav/live_camera.py` |
| Gazebo test of the Pi program | `scripts/run_flow_station_sitl.py` |
| Videos of those simulated flights | `tools/figures/render_flight_videos.py` |
| Test of the Pixhawk update and setup | `scripts/run_pixhawk_setup_sitl.py` |
