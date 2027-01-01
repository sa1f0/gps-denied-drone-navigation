# Pi Performance Workbench

Double-click **Open Pi Workbench.cmd** in the `launchers` folder. The browser shows the hardware test stages, available RAM and storage, measured ARM clock, and the model comparison. Expand **Measurements** in a finished stage to see the actual timing data. The launcher opens a dashboard on the Windows PC that is accessible from this PC only. If the Pi goes offline, the page keeps the most recent saved snapshot and labels it accordingly.

The dashboard follows the `overnight` run in `output/real_flights/pi_workbench_20261129` by default. The **Open results JSON** link gives you a copyable, machine-readable record. Numerical results and the compact model are saved locally under the same folder. The Pi retains its camera recordings under `~/geolocalization-dev/output/pi_workbench_20261129/overnight`.

## Compare a second run

1. Connect the Pi and camera as they will be used, and leave the setup stationary. Note the enclosure, power source, and any airflow in the run notes. Use the same scene and lighting when comparing processing results.
2. Free the camera by stopping any preview or recording that is already open. The benchmark also takes a lock to prevent two copies from using the camera at once.
3. From your Pi terminal, rerun the benchmark below. The run folder is new every time. The temperature cutoff applies to the benchmark. Raspberry Pi's firmware still handles throttling.

```bash
cd ~/geolocalization-dev
project="$PWD"
base="$project/output/pi_workbench_20261129"
tag="retest_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python -B -u "$base/code/tools/pi_workbench.py" \
  --project "$project" \
  --recorder "$HOME/.x500-gcs/1ab3a1ff0c0a0e9d/tools/record_flight_dataset.py" \
  --fixture "$project/output/datasets/20261117_152811_514572/frames" \
  --output "$base/$tag" --candidate "$base/models/compact.onnx" \
  --soak-seconds 900 --note 'Stationary, record case and cooling conditions here'
```

Use `--only idle storage profile compute recovery` for a run without camera access. Use `--only live soak recovery` to repeat the camera and vision load without re-running the other profiles. A small Pi placed inside an enclosure can heat up while stationary. For an enclosure comparison, use the same workload and compare peak temperature, minutes spent throttling, and camera gaps.

The CPU test uses three hash workers plus one memory verifier by default. `--only compute recovery --hash-workers 1` repeats the lower-load check that completed on the uncooled bench.

To watch a fresh run from Windows, open this from PowerShell with the new folder name in the remote status path. Use a different local port if the first dashboard is still open. Set `--target pi@<current-Pi-address>` if DHCP changed the address. The default comes from the `X500_PI` variable, which `launchers/my_pi.cmd` can set (copy `my_pi.example.cmd`); without it, the Pi's usual address and the SSH key already used by this PC.

```powershell
py -3 tools/pi/pi_workbench_dashboard.py --open --port 8797 --remote-status "geolocalization-dev/output/pi_workbench_20261129/retest_REPLACE_WITH_TAG/status.json"
```

## What the timings mean

- **Camera-only gap** is the time between adjacent sensor timestamps. At 20 fps the usual interval is 50 ms. An interval over 75 ms flags a gap. **Queue drops** count recorder backpressure separately.
- **Camera-to-flow** measures the interval from the camera metadata timestamp to the completed optical flow computation on the Pi. A frame can meet the computation deadline and still be late if it waits in a file or a queue. The test does not verify synchronization with a separate sensor clock.
- **Map matching** reports image association work. The sustained load uses a prerecorded detailed image sequence for this job, alongside real live capture and optical flow. Treat its results as a throughput measurement.
- **Top-five retrieval** checks whether the correct label was shortlisted. **Geometry agrees** checks whether a candidate actually passed the fixed image-registration filters and matched the visible marker ID. Use surveyed positions in a separate flight to measure location error in metres.

The report separates the measurements we can reproduce on the bench from physical checks such as the Pixhawk link and the cooling of the installed case.
