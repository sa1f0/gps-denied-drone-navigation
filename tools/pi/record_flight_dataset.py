"""Record FC telemetry and optional camera frames via MAVSDK; never arm or guide."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.dataset import (
    TelemetryStore, camera_arm_timestamp, clean, downward_range_m, frame_record,
)
from localnav.dataset_camera import PiCapture, manual_exposure_controls
from localnav.dataset_preview import Preview
from localnav.mavlink import Link

# Requested rates are best efforts, not evidence of actual measurement rates.
STREAMS = ((0,1),(1,1),(2,1),(24,4),(27,50),(26,20),(30,20),(31,20),
           (29,10),(137,10),(143,10),(32,10),(33,5),(65,5),(132,10),(193,2),(241,4),(49,1),(242,1))
PARAMETERS = ('AHRS_EKF_TYPE','EK3_ENABLE','EK3_SRC1_POSXY','EK3_SRC1_VELXY',
              'EK3_SRC1_POSZ','EK3_SRC1_VELZ','EK3_SRC1_YAW','EK3_SRC2_POSXY',
              'EK3_SRC3_POSXY','GPS1_TYPE','GPS2_TYPE','GPS_TYPE','GPS_TYPE2',
              'VISO_TYPE','RNGFND1_TYPE','RNGFND1_ORIENT')


def write_json(path, value):
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding='utf-8')


async def record(args, link_factory=Link, camera_factory=PiCapture):
    context_profile = json.loads(args.profile.read_text()) if args.profile.exists() else None
    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'frames').mkdir()
    start_ns = time.monotonic_ns()
    store = TelemetryStore(args.max_age_ms)
    raw = (directory / 'telemetry.jsonl').open('w', encoding='utf-8', buffering=1)
    frames = (directory / 'frames.jsonl').open('w', encoding='utf-8', buffering=1)
    monitor = (directory / 'monitor.jsonl').open('w', encoding='utf-8')
    armed_only = args.camera and not args.camera_only and not getattr(args, 'include_disarmed', False)
    counters = dict(frames_saved=0, frames_disarmed_or_unknown_skipped=0,
                    frames_without_fresh_attitude=0, sensor_timestamp_missing=0,
                    frames_with_raw_gps_fix=0, frames_with_downward_range=0,
                    nonmonotonic_sensor_intervals=0, camera_intervals_over_1_5_period=0)
    session = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
        host_start_monotonic_ns=start_ns, host_start_unix_ns=time.time_ns(),
        arguments=vars(args) | {'output': str(directory)},
        frame_association='Latest preceding telemetry by Pi host receipt time; NOT sensor exposure synchronization',
        clocks='Camera SensorTimestamp and FC time_boot_ms/time_usec retained in original units/clocks; no offset or delay correction assumed',
        local_frame='FC local NED origin, not the visual-map origin; body attitude FRD',
        here3_note='Here3 remains connected to FC. FC pose may be GPS-fused. GPS is logged, never disabled by this tool.',
        vio_ready=False, hardware_calibration_verified=False,
        imu_note='MAVLink RAW_IMU/SCALED_IMU rates and sensor identity are not guaranteed; retain FC DataFlash logs for later VIO',
        companion_profile=context_profile,
        commands_sent='Only MAV_CMD_SET_MESSAGE_INTERVAL / MAV_CMD_REQUEST_MESSAGE; optional parameter READS',
        armed_by_this_tool=False, navigation_injected=False,
        camera_armed_only=armed_only,
        notes=args.notes)
    write_json(directory / 'session.json', session)
    phase, error, connected = 'Starting', None, False
    preview, camera, link = None, None, None
    queue = asyncio.Queue(maxsize=2)
    last_camera_ns, last_sensor_ns, last_jpeg = None, None, None
    last_camera_metadata = {}
    requests, parameters = [], {}

    def receive(name, fields, received_ns):
        store.observe(name, fields, received_ns)
        raw.write(json.dumps(clean(dict(message=name, fields=fields,
            received_monotonic_ns=received_ns, received_unix_ns=time.time_ns())), allow_nan=False)+'\n')

    def state():
        now = time.monotonic_ns()
        snapshot = store.snapshot(now)
        capture_state = ('Saving while armed' if store.armed_at(now) else 'Live preview • waiting for ARMED') if armed_only else None
        return clean(dict(status=phase, camera_capture_state=capture_state,
            mode='Camera only; no FC' if args.camera_only else 'FC + camera' if args.camera else 'FC only',
            output=str(directory), elapsed_s=(now-start_ns)/1e9,
            fc_connected=connected, frames_saved=counters['frames_saved'],
            camera_metadata=last_camera_metadata,
            camera_age_ms=(now-last_camera_ns)/1e6 if last_camera_ns else None,
            derived=store.derived(snapshot),
            message_ages_ms={k: dict(age_ms=v['age_ms'], stale=v['stale']) for k,v in snapshot.items()},
            fc_configuration=parameters, camera_dropped=camera.dropped if camera else 0,
            request_results=requests, time_alignment_verified=False,
            note='Reported position can use Here3 GPS. Missing/stale values are unavailable, not zero.'))

    async def ui():
        while True:
            snapshot = state()
            if preview:
                preview.update(snapshot, last_jpeg)
            monitor.write(json.dumps(snapshot, allow_nan=False)+'\n')
            for stream in (raw,frames,monitor):
                stream.flush()
            d = snapshot['derived']
            print(f"{snapshot['camera_capture_state'] or phase} | frames={counters['frames_saved']} | attitude={d['attitude_deg']} | "
                  f"baro={ {k:v['relative_height_m'] for k,v in d['barometers'].items()} } | "
                  f"FC height={d['ekf_height_up_m']} | armed={d['armed']}", flush=True)
            await asyncio.sleep(1)

    def check_link():
        if link and link.reader and link.reader.done():
            if link.reader.cancelled():
                raise RuntimeError('MAVLink receiver cancelled unexpectedly')
            exc = link.reader.exception()
            raise RuntimeError('MAVLink receiver ended') from exc

    async def wait_checked(seconds):
        until = time.monotonic()+seconds
        while time.monotonic() < until:
            check_link()
            await asyncio.sleep(min(.1, max(0, until-time.monotonic())))

    task = None
    camera_stopped = True
    try:
        if not args.no_preview:
            preview = Preview(args.preview_port)
            print(f'Preview on Pi localhost:{preview.port}; laptop needs SSH -L tunnel. See docs/hardware/data_recording.md', flush=True)
        task = asyncio.create_task(ui())
        if not args.camera_only:
            phase = 'Connecting to FC'
            link = link_factory(args.system_id, args.component_id, args.server_port, message_callback=receive)
            await link.connect(args.address, request_streams=False)
            connected = True
            if not args.passive:
                phase = 'Requesting telemetry streams'
                for message_id, hz in STREAMS:
                    try:
                        await link.command(511,[message_id,1e6/hz,0,0,0,0,0],timeout=1.5)
                        requests.append(dict(message_id=message_id, requested_hz=hz, result='accepted'))
                    except (RuntimeError, asyncio.TimeoutError) as exc:
                        requests.append(dict(message_id=message_id, requested_hz=hz, result=repr(exc)))
                    check_link()
                try:
                    await link.command(512,[148,0,0,0,0,0,0],timeout=1.5)
                except (RuntimeError, asyncio.TimeoutError) as exc:
                    requests.append(dict(message_id=148, result=repr(exc)))
            if not args.skip_parameters:
                phase = 'Reading EKF/GPS configuration'
                for name in PARAMETERS:
                    try:
                        parameters[name] = await asyncio.wait_for(link.system.param.get_param_int(name), 1.5)
                    except Exception:
                        parameters[name] = None
                    check_link()
            # Baseline is collected only in this explicit settling period.
            store.baseline_samples.clear()
            phase = f'Stationary pressure baseline ({args.warmup:g}s)'
            await wait_checked(args.warmup)
        store.finish_baseline()
        if args.camera:
            phase = 'Starting camera'
            camera = camera_factory(args, asyncio.get_running_loop(), queue)
            camera.start()
            deadline = time.monotonic()+15
            while not camera.started.is_set():
                if time.monotonic() > deadline:
                    raise RuntimeError('Camera startup timeout')
                await wait_checked(.1)
            if camera.error:
                raise RuntimeError(camera.error)
            write_json(directory / 'camera_configuration.json', camera.configuration)
        phase = 'Recording'
        deadline = time.monotonic()+args.seconds
        first_frame_deadline = time.monotonic()+10
        while time.monotonic() < deadline:
            check_link()
            if task.done():
                task.result()
            if camera and camera.error:
                raise RuntimeError(camera.error)
            if camera and time.monotonic() > first_frame_deadline and last_camera_ns is None:
                raise RuntimeError('Camera started but delivered no frames')
            if camera and last_camera_ns and time.monotonic_ns()-last_camera_ns > 10_000_000_000:
                raise RuntimeError('Camera has not delivered frames for ten seconds')
            if not camera:
                await wait_checked(.1)
                continue
            try:
                item = await asyncio.wait_for(queue.get(), .2)
            except asyncio.TimeoutError:
                continue
            jpeg = item.pop('jpeg')
            cutoff = item['host_received_monotonic_ns']
            last_camera_ns, last_jpeg = cutoff, jpeg
            last_camera_metadata = item['metadata']
            sensor_ns = item['sensor_timestamp_ns']
            armed = store.armed_at(camera_arm_timestamp(item)) if not args.camera_only else None
            if armed_only and armed is not True:
                counters['frames_disarmed_or_unknown_skipped'] += 1
                last_sensor_ns = None
                continue
            filename = f"frames/{counters['frames_saved']:06d}.jpg"
            row = frame_record(store, item, filename, armed)
            await asyncio.to_thread((directory / filename).write_bytes, jpeg)
            frames.write(json.dumps(clean(row), allow_nan=False)+'\n')
            counters['frames_saved'] += 1
            counters['frames_without_fresh_attitude'] += row['derived']['attitude_deg'] is None
            counters['frames_with_raw_gps_fix'] += bool((row['derived']['gps'] or {}).get('raw_position_valid'))
            counters['frames_with_downward_range'] += any(
                downward_range_m(sample['fields']) is not None
                for key, sample in row['telemetry'].items()
                if key.startswith('DISTANCE_SENSOR:') and not sample['stale'])
            if not isinstance(sensor_ns, int):
                counters['sensor_timestamp_missing'] += 1
            elif last_sensor_ns is not None:
                delta = sensor_ns-last_sensor_ns
                counters['nonmonotonic_sensor_intervals'] += delta <= 0
                counters['camera_intervals_over_1_5_period'] += delta > 1.5e9/args.fps
            if isinstance(sensor_ns, int):
                last_sensor_ns = sensor_ns
        if not args.camera_only and not store.counts.get('HEARTBEAT'):
            raise RuntimeError('No FC heartbeat was recorded')
        if args.camera and last_camera_ns is None:
            raise RuntimeError('No camera frame arrived')
        if armed_only and not counters['frames_saved']:
            print('Telemetry saved. No fresh ARMED heartbeat coincided with a camera frame.', flush=True)
        phase = 'Finished'
    except asyncio.CancelledError:
        error, phase = 'Operator interrupted recording', 'Interrupted'
        raise
    except Exception as exc:
        error, phase = repr(exc), 'Failed'
        raise
    finally:
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if camera:
            camera_stopped = await asyncio.to_thread(camera.close)
        if link:
            link.close()
            if link.reader:
                await asyncio.gather(link.reader, return_exceptions=True)
        write_json(directory / 'diagnostics.json', dict(parameters=parameters, stream_requests=requests,
            firmware=link.latest.get('AUTOPILOT_VERSION') if link else None,
            pressure_reference_hpa=store.references, observed=store.rates()))
        write_json(directory / 'summary.json', dict(**counters, completed=error is None, error=error,
            elapsed_s=(time.monotonic_ns()-start_ns)/1e9, observed=store.rates(),
            camera_armed_only=armed_only,
            camera_queue_dropped=camera.dropped if camera else 0, camera_stopped=camera_stopped,
            camera_error=camera.error if camera else None, reboot_events=store.reboots,
            fc_connected=connected, time_alignment_verified=False, vio_ready=False,
            gnss_denied_verified=False,
            missing_monitor_topics=[] if args.camera_only else [label for label, names in (
                ('attitude', ('ATTITUDE','ATTITUDE_QUATERNION')), ('pressure', ('SCALED_PRESSURE','SCALED_PRESSURE2','SCALED_PRESSURE3')),
                ('local_position', ('LOCAL_POSITION_NED',)), ('imu', ('RAW_IMU','SCALED_IMU','HIGHRES_IMU')))
                if not any(store.counts.get(n) for n in names)],
            armed_by_this_tool=False, navigation_injected=False))
        if preview:
            preview.update(state(), last_jpeg)
            await asyncio.to_thread(preview.close)
        for stream in (raw,frames,monitor):
            stream.close()
        print('Session saved:', directory, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--address', help='FC URL, e.g. serial:///dev/serial/by-id/ACTUAL_FC:115200')
    p.add_argument('--camera', action='store_true')
    p.add_argument('--camera-only', action='store_true', help='No FC connection; all telemetry remains unavailable')
    p.add_argument('--include-disarmed', action='store_true', help='Save disarmed images during bench capture with --camera and --address')
    p.add_argument('--lens-position', type=float)
    p.add_argument('--exposure-us', type=int, help='Manual exposure in microseconds. Omit for automatic exposure.')
    p.add_argument('--analogue-gain', type=float, default=1., help='Gain multiplier when using manual exposure')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--fps', type=float, default=20)
    p.add_argument('--seconds', type=float, default=120)
    p.add_argument('--warmup', type=float, default=5, help='Stationary pressure-baseline period, not total sensor warm-up')
    p.add_argument('--max-age-ms', type=float, default=300)
    p.add_argument('--system-id', type=int, default=1)
    p.add_argument('--component-id', type=int, default=1)
    p.add_argument('--server-port', type=int, default=50051)
    p.add_argument('--preview-port', type=int, default=8788)
    p.add_argument('--no-preview', action='store_true')
    p.add_argument('--passive', action='store_true', help='Do not request stream rates; log what FC already sends')
    p.add_argument('--skip-parameters', action='store_true')
    p.add_argument('--notes', default='')
    p.add_argument('--profile', type=Path, default=Path('config/companion.json'), help='Saved as context only; --address and camera CLI settings remain authoritative')
    p.add_argument('--output', type=Path, default=Path('output/datasets')/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    return p


def main():
    p = parser()
    a = p.parse_args()
    a.camera = a.camera or a.camera_only
    if a.camera_only and a.address:
        p.error('--camera-only cannot also connect to an FC')
    if not a.camera_only and not a.address:
        p.error('Specify --address or --camera-only')
    if a.camera and (a.lens_position is None or not math.isfinite(a.lens_position) or a.lens_position < 0):
        p.error('Camera recording requires a visually checked --lens-position')
    if a.exposure_us is not None and not a.camera:
        p.error('Manual exposure requires camera recording.')
    try:
        manual_exposure_controls(a.exposure_us, a.analogue_gain, a.fps)
    except ValueError as error:
        p.error(str(error))
    if not all(math.isfinite(v) for v in (a.seconds,a.warmup,a.fps,a.max_age_ms)) or not (
        1 <= a.seconds <= 7200 and 0 <= a.warmup <= 600 and 1 <= a.fps <= 60 and
        64 <= a.width <= 4608 and 64 <= a.height <= 2592 and 1 <= a.max_age_ms <= 5000 and
        1 <= a.system_id <= 255 and 1 <= a.component_id <= 255 and
        1 <= a.server_port <= 65535 and 0 <= a.preview_port <= 65535):
        p.error('Invalid duration, rate, image size, freshness, ID or port')
    try:
        asyncio.run(record(a))
    except KeyboardInterrupt:
        p.exit(130, 'Recording stopped; check the saved summary.\n')
    except Exception as exc:
        p.exit(1, 'Recording failed: '+str(exc)+'\n')


if __name__ == '__main__':
    main()
