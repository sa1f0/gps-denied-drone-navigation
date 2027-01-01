# Test the Pixhawk on the bench

One button in the [X500 Station app](x500_station.md) checks the Pixhawk, follows you while you move it, and saves a report. It takes a few minutes. It only reads: nothing is armed, no motor turns and no setting changes.

> **Not yet run on the real Pixhawk.** Tested with a made-up Pixhawk only.

## Get ready

- [ ] **Propellers off.**
- [ ] **Flight battery unplugged.** The Pixhawk runs from its USB cable to the Pi.
- [ ] Pi on its own 5 V, 5 A supply, with enough cable to lift the drone half a metre.
- [ ] USB **data** cable from the Pi to the Pixhawk's own USB socket.
- [ ] Transmitter on, throttle stick all the way down.
- [ ] Drone on a flat table, not touched.
- [ ] Laptop on the same network as the Pi.

## Run it

1. Open `X500 Station.exe` and press **Connect**.
2. On **Check**, press **Test the Pixhawk** and confirm the list.
3. Don't touch the drone until it says **Now move it by hand**.
4. Follow the list on the right. Each line ticks itself:

| Do this | It shows that |
|---|---|
| Each stick to both ends | The radio is calibrated and every channel arrives |
| Mode switch through its three positions | The switch works |
| Tilt right, then nose down | The Pixhawk is mounted the right way round |
| Turn right, kept level | The heading follows, in the right direction |
| Lift half a metre, kept level | Height sensor and air pressure agree |

5. When every line is ticked, the report saves itself. If you can't do one, press **Finish and save report**. The report then says what is missing.
6. Press **Open report**.

Reports are in `Documents\X500 Station\Pixhawk tests`. Beside each one is a `.param` file with every setting, which QGroundControl and Mission Planner can read. Keep the first one as your backup.

## Read the result

| Result | What to do |
|---|---|
| **Problem** | Solve it before flying. What to do stands under each line |
| **Look at this**, **Not measured** | Read it and decide |
| **Needs open sky** | Normal indoors. Run **Check everything** again outside before flying |

- **Firmware is red on 4.7.0 to 4.7.2.** These have a [throttle fault](preflight_card.md). [Update to 4.7.3](x500_station.md#update-and-set-up-the-pixhawk), then run this test again.
- **Position filter** can also be red indoors, because it needs GPS. Look again outside.
- **No Pixhawk found:** try another USB cable first. Many only charge.

## What it can't tell you

Motor order and direction: use [Turn the motors](x500_station.md#turn-the-motors) on the **Debug** page. Propellers, the flight battery, vibration and how it flies: use the [preflight card](preflight_card.md).
