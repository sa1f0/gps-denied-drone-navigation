# X500 Station

A Windows app for the X500: live telemetry, camera tuning, and one-slide missions including the vision hold. It talks to the Pi over SSH and installs its own Pi files. It never changes Pixhawk parameters.

## Start it

Open `X500 Station.exe` and keep the whole folder together. To look around with nothing connected, open the demo from PowerShell in that folder:

```powershell
& ".\X500 Station.exe" --demo
```

From source:

```powershell
& "$HOME\venvs\x500_station\Scripts\python.exe" tools/packaging/package_x500_station.py --payload-only
& "$HOME\venvs\x500_station\Scripts\python.exe" tools/station/x500_station.py
```

## Try it with only the Pi and camera

1. **Setup:** check the Pi address, then press **Connect**.
2. **Camera → Start camera.** Point it at a textured surface.
3. **Focus once and lock.** For flying, do this at flying height. Focus stays fixed afterwards.
4. **Exposure:** untick Automatic and use about 2 ms in daylight. Raise the gain if the picture is dark.
5. Aim for 200 or more **trackable points**.
6. **Motion tracking test:** enter the camera's height, press **Start tracking**, and slide the camera sideways while keeping it level. The orange line follows it. Without a Pixhawk the app assumes the camera is level, so tilting it looks like movement.

## Record without flying

Propellers off, Pi and Pixhawk connected. On **Camera**, lock the focus, tick **Record** and press **Start tracking**. The drone doesn't have to be armed. Copy the recording from **Logs**. [How to carry it and turn it into a map](../guides/mapping.md#without-flying).

## Fly

The checklist must be all ticks before **Prepare flight** works. The Pi then checks the drone again, and only the slider arms it.

| Mission | What it does |
|---|---|
| Hover | Takes off, hovers on GPS, lands |
| Out and back | Flies forward and returns on GPS, lands |
| Square | 2 × 2 m on GPS, lands |
| Vision hold | Flies out on GPS, compares vision with GPS for 5 s, holds on vision, returns to GPS, lands |

- **LAND** ends any mission. A vision hold goes back to GPS first.
- **Pilot takeover:** move roll or pitch about halfway, or change mode on the transmitter. The stick method selects Alt Hold, so **keep the throttle stick centred** during missions. With the throttle down, the drone descends as soon as Alt Hold starts.
- **Laptop disconnects:** the Pi finishes the mission and lands.
- **Pi stops during a vision hold:** the Pixhawk took about 8 s to notice in simulation and the drone drifted 3.7 m before it landed. **The pilot must take over at once.** Keep at least 5 m clear on every side.

Every mission is recorded on the Pi if the camera is on. Copy it from **Logs**, then replay it with `tools/flow/flow_bench.py`.

## Before the first vision hold

- Calibration file made at flight focus and image size, saved on the Pi as `calibration/camera.json`. The 3D-printed tiles in `docs/hardware/tag_tiles.md` make one.
- Camera and rangefinder positions measured and entered in **Setup**.
- Vision parameters set on the Pixhawk (see `config/flow_hold_sitl.parm`). They have not been applied. The app checks them and refuses to start a vision hold if they are wrong.
- With `VISO_TYPE` set to 1, the Pixhawk **won't arm in any mode unless the Pi is running and connected in this app**. Set it back to 0 to fly without the Pi.
- A carried, props-off pass over the printed sheets that passes the 0.5 m limit.

## Build the app

```powershell
& "$HOME\venvs\x500_station\Scripts\python.exe" tools/packaging/package_x500_station.py
```

Use a python.org Python. Anaconda's Python can't load the current Qt.

## Files

| Part | File |
|---|---|
| App | `tools/station/x500_station.py`, `tools/station/station_ui/` |
| Pi program | `tools/station/flow_station_agent.py`, `localnav/flow_station.py` |
| Missions | `localnav/flow_mission.py` |
| Camera | `localnav/live_camera.py` |
| Gazebo test of the Pi program | `scripts/run_flow_station_sitl.py` |
