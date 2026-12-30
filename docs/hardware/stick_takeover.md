# Stick takeover on the Pixhawk

The Pi already hands you the drone when you move a stick. If the Pi crashes or its cable comes off, it can't. This small script does the same **on the Pixhawk itself**.

**Tested only in simulation.** It has never run on a real Pixhawk.

## What it does

While the Pi flies the drone (Guided mode, and the landing after it), moving any stick by 15% switches to **Alt Hold**. In every other mode it does nothing. If the drone was holding on vision, it also puts the position source back on GPS.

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

In all of these the Pi's own takeover was switched off, so only the script could react.

## Put it on the Pixhawk

You need the Pixhawk's SD card and QGroundControl. **Take the propellers off first.**

1. Set the parameter `SCR_ENABLE` to `1` and restart the Pixhawk. This makes a folder `APM/scripts` on the SD card.
2. Copy [`tools/pixhawk/stick_takeover.lua`](../../tools/pixhawk/stick_takeover.lua) into `APM/scripts`.
3. Restart. The message **"Stick takeover is on"** must appear. If it says **OFF**, calibrate the transmitter.

The script reads the transmitter's calibration when it starts. Restart the Pixhawk after calibrating again.

## Test it before trusting it

It only acts in the air, so a check on the bench can't show that it works. On the first flight, at a safe height with plenty of room:

1. Hover in Guided, with the throttle stick in the middle and a thumb on the mode switch.
2. Move the roll stick a little.
3. The mode must change to Alt Hold, with the message "Pilot moved roll: Alt Hold". If not, use the mode switch and land.

This tests the Pi and the Pixhawk script together, because the Pi reacts to the same move.

**To remove it:** delete the file, or set `SCR_ENABLE` to `0`.
