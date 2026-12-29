import asyncio
import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from urllib.request import urlopen

from localnav.dataset import TelemetryStore, clean
from localnav.dataset_preview import Preview
from localnav.mavlink import Link
from tools.pi.record_flight_dataset import parser, record


class DatasetContracts(unittest.TestCase):
    def test_link_observer_records_only_target_autopilot(self):
        delivered = []
        async def messages(_):
            for system_id in (2, 1):
                yield SimpleNamespace(system_id=system_id, component_id=1,
                    fields_json='{"press_abs":910}', message_name='SCALED_PRESSURE')
        link = Link(message_callback=lambda *row: delivered.append(row))
        link.system = SimpleNamespace(mavlink_direct=SimpleNamespace(message=messages))
        asyncio.run(link._read())
        self.assertEqual(len(delivered), 1)
        self.assertEqual(delivered[0][0], 'SCALED_PRESSURE')
        self.assertEqual(delivered[0][1]['press_abs'], 910)
        self.assertGreater(delivered[0][2], 0)

    def test_frame_join_never_attaches_a_future_message(self):
        store = TelemetryStore()
        store.observe('ATTITUDE', {'yaw': 1}, 100)
        store.observe('ATTITUDE', {'yaw': 2}, 300)
        self.assertEqual(store.snapshot(200)['ATTITUDE']['fields']['yaw'], 1)
        self.assertNotIn('ATTITUDE', store.snapshot(99))

    def test_stale_and_missing_pose_remain_unavailable(self):
        store = TelemetryStore(max_age_ms=100)
        store.observe('ATTITUDE', dict(roll=0,pitch=0,yaw=0), 1)
        store.observe('LOCAL_POSITION_NED', dict(x=0,y=0,z=0), 1)
        result = store.derived(store.snapshot(200_000_001))
        self.assertIsNone(result['attitude_deg'])
        self.assertIsNone(result['local_ned'])
        self.assertIsNone(result['armed'])

    def test_pressure_is_relative_to_its_own_sensor_baseline(self):
        store = TelemetryStore()
        for i in range(5):
            store.observe('SCALED_PRESSURE', dict(press_abs=910,temperature=32767), i)
            store.observe('SCALED_PRESSURE2', dict(press_abs=911), i)
        store.finish_baseline()
        store.observe('SCALED_PRESSURE', dict(press_abs=909.8), 10)
        result = store.derived(store.snapshot(10))['barometers']
        self.assertGreater(result['SCALED_PRESSURE']['relative_height_m'], 0)
        self.assertEqual(result['SCALED_PRESSURE2']['relative_height_m'], 0)
        self.assertEqual(result['SCALED_PRESSURE']['pressure_hpa'], 909.8)

    def test_short_baseline_does_not_invent_height(self):
        store = TelemetryStore()
        store.observe('SCALED_PRESSURE', dict(press_abs=910), 1)
        store.finish_baseline()
        self.assertIsNone(store.derived(store.snapshot(1))['barometers']['SCALED_PRESSURE']['relative_height_m'])

    def test_range_instances_and_invalid_readings(self):
        store = TelemetryStore()
        store.observe('DISTANCE_SENSOR', dict(id=0,current_distance=123,min_distance=10,max_distance=200,orientation=25), 1)
        store.observe('DISTANCE_SENSOR', dict(id=1,current_distance=65535,min_distance=10,max_distance=200,orientation=0), 1)
        ranges = store.derived(store.snapshot(1))['ranges']
        self.assertEqual(len(ranges), 2)
        self.assertEqual(ranges[0]['slant_range_m'], 1.23)
        self.assertTrue(ranges[0]['downward'])
        self.assertIsNone(ranges[1]['slant_range_m'])

    def test_fc_reboot_invalidates_previous_baseline(self):
        store = TelemetryStore()
        for i in range(5):
            store.observe('SCALED_PRESSURE', dict(time_boot_ms=10000+i,press_abs=910), i)
        store.finish_baseline()
        store.observe('SCALED_PRESSURE', dict(time_boot_ms=10,press_abs=910), 10)
        self.assertEqual(store.reboots, 1)
        self.assertFalse(store.references)

    def test_units_and_nonfinite_fields(self):
        store = TelemetryStore()
        store.observe('ATTITUDE_QUATERNION', dict(q1=1,q2=0,q3=0,q4=0), 1)
        store.observe('LOCAL_POSITION_NED', dict(x=4,y=2,z=-1.5), 1)
        store.observe('GLOBAL_POSITION_INT', dict(relative_alt=1500), 1)
        d = store.derived(store.snapshot(1))
        self.assertEqual(d['attitude_deg']['yaw_deg'], 0)
        self.assertEqual(d['ekf_height_up_m'], 1.5)
        self.assertEqual(d['fc_relative_altitude_m'], 1.5)
        self.assertIsNone(clean({'x': float('nan')})['x'])

    def test_preview_is_read_only_and_serves_exact_jpeg_bytes(self):
        preview = Preview(0)
        try:
            preview.update({'test': 1}, b'jpeg-test')
            root = f'http://127.0.0.1:{preview.port}'
            self.assertEqual(json.load(urlopen(root+'/state'))['test'], 1)
            self.assertEqual(urlopen(root+'/frame.jpg').read(), b'jpeg-test')
            self.assertIn(b'FC pose may use Here3 GPS', urlopen(root).read())
        finally:
            preview.close()

    def test_recorder_preserves_raw_stream_and_frame_attachment_without_control(self):
        class FakeLink:
            def __init__(self, *args, message_callback=None):
                self.callback = message_callback
                self.latest, self.reader, self.commands = {}, None, []
                self.system = SimpleNamespace(param=SimpleNamespace(get_param_int=self.param))
            async def param(self, name):
                return 3
            async def connect(self, address, request_streams=True):
                self.assertions = request_streams
                for name,fields in [('HEARTBEAT',dict(base_mode=0)),('ATTITUDE',dict(roll=.1,pitch=.2,yaw=.3)),
                                    ('GPS_RAW_INT',dict(fix_type=3,lat=123,lon=456))]:
                    self.callback(name, fields, time.monotonic_ns())
            async def command(self, command, *args, **kwargs):
                if command not in (511,512):
                    raise AssertionError('Unexpected control command')
                self.commands.append(command)
            def close(self):
                pass

        class FakeCamera:
            def __init__(self, args, loop, queue):
                self.started = threading.Event()
                self.error, self.dropped, self.configuration = None, 0, {'fake': True}
                self.queue = queue
            def start(self):
                self.queue.put_nowait(dict(sequence=0,host_received_monotonic_ns=time.monotonic_ns(),
                    host_received_unix_ns=3,sensor_timestamp_ns=4,metadata={},jpeg=b'jpeg-test'))
                self.started.set()
            def close(self):
                return True

        with tempfile.TemporaryDirectory() as directory:
            args = parser().parse_args(['--address','unused','--camera','--lens-position','1',
                '--seconds','.05','--warmup','0','--no-preview','--include-disarmed',
                '--output',str(Path(directory)/'session')])
            with contextlib.redirect_stdout(io.StringIO()):
                asyncio.run(record(args, FakeLink, FakeCamera))
            session = args.output
            row = json.loads((session/'frames.jsonl').read_text())
            self.assertEqual(row['telemetry']['GPS_RAW_INT']['fields']['lat'],123)
            self.assertIsNone(row['derived']['local_ned'])
            self.assertFalse(row['alignment_verified'])
            self.assertEqual((session/row['image']).read_bytes(),b'jpeg-test')
            self.assertFalse(json.loads((session/'summary.json').read_text())['navigation_injected'])
            self.assertEqual(len((session/'telemetry.jsonl').read_text().splitlines()),3)

    def test_arm_gate_uses_the_last_fresh_heartbeat_at_capture(self):
        store = TelemetryStore()
        self.assertIsNone(store.armed_at(500))
        heartbeat = dict(autopilot=3, type=2)
        store.observe('HEARTBEAT', heartbeat | dict(base_mode=0), 1_000_000_000)
        store.observe('HEARTBEAT', heartbeat | dict(base_mode=128), 2_000_000_000)
        store.observe('HEARTBEAT', heartbeat | dict(base_mode=0), 3_000_000_000)
        self.assertFalse(store.armed_at(1_999_999_999))
        self.assertTrue(store.armed_at(2_500_000_000))
        self.assertFalse(store.armed_at(3_000_000_000))
        self.assertIsNone(store.armed_at(4_700_000_000))

    def test_arm_only_recording_saves_armed_frame_and_all_three_heartbeats(self):
        link = None

        class FakeLink:
            reader = None
            latest = {}

            def __init__(self, *args, message_callback):
                nonlocal link
                link = self
                self.receive = message_callback

            async def connect(self, address, request_streams):
                pass

            def close(self):
                pass

        class FakeCamera:
            error, dropped, configuration = None, 0, {}

            def __init__(self, args, loop, queue):
                self.started = threading.Event()
                self.loop, self.queue = loop, queue

            def step(self, sequence, armed):
                # Windows' clock ticks every 16 ms, so two steps can read the same time.
                timestamp = time.monotonic_ns() + sequence * 1_000_000
                link.receive('HEARTBEAT', dict(autopilot=3, type=2, base_mode=128 if armed else 0), timestamp)
                self.queue.put_nowait(dict(sequence=sequence, host_received_monotonic_ns=timestamp,
                    host_received_unix_ns=3, sensor_timestamp_ns=timestamp, metadata={}, jpeg=bytes([sequence])))

            def start(self):
                for i, armed in enumerate((False, True, False)):
                    self.loop.call_later(.025 * i, self.step, i, armed)
                self.started.set()

            def close(self):
                return True

        with tempfile.TemporaryDirectory() as directory:
            args = parser().parse_args(['--address','unused','--camera','--lens-position','1', '--seconds','.15',
                '--warmup','0','--no-preview','--passive','--skip-parameters','--output',str(Path(directory)/'session')])
            with contextlib.redirect_stdout(io.StringIO()):
                asyncio.run(record(args, FakeLink, FakeCamera))
            row, = (args.output/'frames.jsonl').read_text().splitlines()
            frame = json.loads(row)
            self.assertEqual(frame['sequence'], 1)
            self.assertTrue(frame['armed_at_capture'])
            self.assertEqual(len((args.output/'telemetry.jsonl').read_text().splitlines()), 3)
            self.assertEqual(json.loads((args.output/'summary.json').read_text())['frames_disarmed_or_unknown_skipped'], 2)

    def test_failed_camera_leaves_summary_and_raw_telemetry(self):
        class BadCamera:
            def __init__(self,*args):
                self.started = threading.Event()
                self.configuration, self.error, self.dropped = {}, 'Disconnected camera', 0
            def start(self): self.started.set()
            def close(self): return True
        with tempfile.TemporaryDirectory() as directory:
            args = parser().parse_args(['--camera-only','--camera','--lens-position','1',
                '--seconds','.05','--no-preview','--output',str(Path(directory)/'session')])
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'Disconnected'):
                asyncio.run(record(args, camera_factory=BadCamera))
            self.assertFalse(json.loads((args.output/'summary.json').read_text())['completed'])


if __name__ == '__main__':
    unittest.main()
