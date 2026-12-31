# X500 manual-test preflight card

Use with the identified firmware's instructions. This card does not authorize autonomous flight.

**Faster:** the app's [Check page](x500_station.md#6-check-the-drone) does the lines marked † in a few seconds, and its "Move it by hand" part does the ones marked ‡. The rest needs your eyes and hands.

> **ArduCopter 4.7.0 to 4.7.2: update to 4.7.3 before flying.** The [app](x500_station.md#update-and-set-up-the-pixhawk) can do it. When strong vibration switches the vibration protection on, the throttle can jump between nothing and full. [ArduPilot's fix](https://github.com/ArduPilot/ardupilot/pull/34607), [release note](https://discuss.ardupilot.org/t/copter-4-7-3-released/146256). In our simulation of 4.7.2 the throttle went from 0 to 100% and jumped 25 times in 25 s. With the protection off (`FS_VIBE_ENABLE` 0) it never jumped. In the same test, 4.7.3 stayed between 0 and 49% with one jump. One simulated flight each, with ArduPilot's simple drone model and a made-up sensor error: `scripts/run_vibration_sitl.py`.

## Before fitting propellers

- [ ] Aircraft/controller/firmware identified; parameters backed up †; physical setup and calibration checks recorded.
- [ ] Frame and controller orientation correct; motor output order and rotation verified **with props removed**.
- [ ] RC axes/endpoints/mode switches verified ‡; link-loss detection and configured recovery actions checked on the bench.
- [ ] Battery healthy, correct cell count; voltage/current monitor credible; failsafe settings fit this battery and test environment.
- [ ] Sensors healthy and settled †; attitude display follows physical movement ‡; compass environment acceptable.
- [ ] Structure, motor mounts, wiring, landing gear, camera/Pi retention and center of gravity checked.
- [ ] No outstanding pre-arm faults; normal checks active †. No force-arm or global bypass of a GPS-related failure.
- [ ] Logging/storage enabled and usable; previous logs copied; camera/FC test IDs and times written down.
- [ ] Companion runs recording/diagnostics only. No autonomous startup, navigation injection or guided commands.

## In the designated flight area

- [ ] Use the lab's approved flight arrangement, clear area, escape/landing space and any required pilot/observer. A normal occupied bench room is not a tuning area.
- [ ] Correct, undamaged, securely fitted propellers match the verified motor directions.
- [ ] Transmitter ready; battery charged; no loose cable can contact a propeller; aircraft is free of restraints that invalidate the planned flight.
- [ ] Initial ArduCopter test uses the supported Stabilize-first procedure. Pilot understands throttle behavior and the actual switch positions.
- [ ] No position-dependent mode or recovery action is assumed to work without a valid position solution. Check the release-specific setup.
- [ ] Initial flight is short and conservative; landing and emergency procedures are agreed.

## Land / stop the test if

- [ ] Unexpected motor/attitude response, growing oscillation, loss of control, severe drift, power/sensor fault or unsafe people/obstacles appear.
- [ ] Return to props-off inspection for changes. Do not continue tuning through an unexplained fault.

## After landing

- [ ] Confirm disarmed and disconnect propulsion power before handling.
- [ ] Inspect damage, loose hardware, motor/ESC/battery condition and mounts.
- [ ] Save logs and parameter changes with the test ID; record behavior before the next change.
- [ ] Inspect desired/actual response and vibration/clipping before further tuning. AutoTune requires a stable baseline and a suitable test area.

Sources: [pre-arm checks](https://ardupilot.org/copter/docs/common-prearm-safety-checks.html), [motor order](https://ardupilot.org/copter/docs/connect-escs-and-motors.html), [initial tuning](https://ardupilot.org/copter/docs/initial-tuning-flight.html), [tuning sequence](https://ardupilot.org/copter/docs/tuning-process-instructions.html).
