# X500 manual-test preflight card

Use with the identified firmware's instructions. This card does not authorize autonomous flight.

## Before fitting propellers

- [ ] Aircraft/controller/firmware identified; parameters backed up; physical setup and calibration checks recorded.
- [ ] Frame and controller orientation correct; motor output order and rotation verified **with props removed**.
- [ ] RC axes/endpoints/mode switches verified; link-loss detection and configured recovery actions checked on the bench.
- [ ] Battery healthy, correct cell count; voltage/current monitor credible; failsafe settings fit this battery and test environment.
- [ ] Sensors healthy and settled; attitude display follows physical movement; compass environment acceptable.
- [ ] Structure, motor mounts, wiring, landing gear, camera/Pi retention and center of gravity checked.
- [ ] No outstanding pre-arm faults; normal checks active. No force-arm or global bypass of a GPS-related failure.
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
