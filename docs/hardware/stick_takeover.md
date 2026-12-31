# Stick takeover on the Pixhawk

The Pi already hands you the drone when you move a stick. If the Pi crashes or its cable comes off, it can't. This small script does the same **on the Pixhawk itself**.

**Tested only in simulation.** It has never run on a real Pixhawk.

## What it does

Whenever a computer flies the drone, moving any stick by 15% switches to **Alt Hold**. If the drone was holding on vision, it also puts the position source back on GPS.

| Mode | A stick moves |
|---|---|
| Guided, Return to launch, Smart return, Land, Brake, Circle, Auto, Follow, Guided without GPS, Avoid | Alt Hold |
| Stabilize, Alt Hold, Loiter, PosHold and the other modes you fly by hand | Nothing changes. The sticks already fly the drone |

- **Failsafes too.** A return or landing that the Pixhawk started by itself, for example because of a low battery, also ends when you move a stick. Then you have to land it.
- **No transmitter, no takeover.** If the signal is lost, the script does nothing and the Pixhawk's own failsafe carries on.
- **Lowering the throttle** doesn't stop a landing.
- **Choosing a mode with a stick held over:** outside Guided, a stick only counts after it has been back in the middle. Otherwise switching to Return while still steering would cancel the return at once.
- **The throttle** counts only after it has rested near the middle.

The Pi has the same rules in every mode while it is connected in the app, not only during its missions. The script is there for when the Pi can't.

![A stick moves and the pilot takes over](../images/steps/takeover.gif)

Your mode switch still works as before, and stays the first thing to reach for.

| Simulated flight | Result |
|---|---|
| Pi stopped during a GPS hover, yaw stick moved | Alt Hold after 0.10 and 0.18 s |
| Pi stopped during a vision hold, roll stick moved | Alt Hold after 0.09 s in both flights, position source back on GPS |
| Roll stick during a vision hold | Alt Hold after 0.18 s |
| Throttle pushed during a vision hold | Alt Hold after 0.17 s |
| Pitch stick while landing | Alt Hold after 0.10 s |
| No stick moved, 20 s vision hold | Nothing happened, as it should. The mission landed by itself |

**Every mode**, 31 December 2026. One flight for the script and one for the Pi. In each, the drone was put into a mode, left alone for 2.5 s, and then one stick was moved:

| Mode | With the script only | With the Pi only |
|---|---|---|
| Guided | 0.19 s | 0.19 s |
| Circle | 0.08 s | 0.19 s |
| Brake | 0.09 s | 0.20 s |
| Guided without GPS | 0.19 s | 0.20 s |
| Return to launch | 0.19 s | 0.20 s |
| Smart return | 0.10 s | 0.20 s |
| Land | 0.20 s | 0.20 s |
| Loiter | Stayed in Loiter, as it should | Same |
| Return, chosen while a stick was held over | Kept returning until the stick was let go and moved again | Same |

Auto, Follow, Avoid and Auto return use the same rule but were not flown.

In the first table the Pi's own takeover was switched off, so only the script could react.

## Put it on the Pixhawk

**Take the propellers off first.** The app can do all of this: [Update and set up the Pixhawk](x500_station.md#update-and-set-up-the-pixhawk).

By hand, you need the Pixhawk's SD card and QGroundControl:

1. Set the parameter `SCR_ENABLE` to `1` and restart the Pixhawk. This makes a folder `APM/scripts` on the SD card.
2. Copy [`tools/pixhawk/stick_takeover.lua`](../../tools/pixhawk/stick_takeover.lua) into `APM/scripts`.
3. Restart. The message **"Stick takeover is on"** must appear. If it says **OFF**, calibrate the transmitter.

The script reads the transmitter's calibration when it starts. Restart the Pixhawk after calibrating again.

## Test it before trusting it

It only acts in the air, so a check on the bench can't show that it works. On the first flight, at a safe height with plenty of room:

1. Hover in Guided, with the throttle stick in the middle and a thumb on the mode switch.
2. Move the roll stick a little.
3. The mode must change to Alt Hold, with the message "Pilot moved roll: Alt Hold". If not, use the mode switch and land.

This tests the Pi and the Pixhawk script together, because the Pi reacts to the same move. To see that the script runs, press **Check everything** in the [app](x500_station.md#6-check-the-drone): "Stick takeover on the Pixhawk" must say Running.

**To remove it:** delete the file, or set `SCR_ENABLE` to `0`.
