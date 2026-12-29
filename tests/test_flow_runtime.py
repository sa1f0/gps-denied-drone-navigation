"""Run the live loop on a rendered recording and check what the FC would receive."""
import asyncio
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.flow.flow_bench import Options, replay
from localnav.flow_odometry import LOST
from localnav.flow_pipeline import FlowPipeline, PipelineConfig
from localnav.flow_runtime import FlowRuntime, Output, Recorder, check_vision_parameters
from localnav.geometry import body_to_ned
from tests.test_flow_bench import make_session


def estimate(**changes):
    values = dict(quality=90, position=np.array([1., 2.]), velocity=np.array([.5, 0.]), velocity_known=True,
                  sigma_m=.1, reset_count=3)
    return SimpleNamespace(**(values | changes))


class OutputTest(unittest.TestCase):
    def test_velocity_is_sent_in_the_body_frame(self):
        angles = (.1, -.05, 2.)
        fields = Output().message(12.5, angles, estimate(), 1.4)
        back = body_to_ned(*angles) @ np.array([fields["vx"], fields["vy"], fields["vz"]])
        np.testing.assert_allclose(back, [.5, 0, 0], atol=1e-9)
        self.assertEqual((fields["x"], fields["y"], fields["z"]), (1., 2., -1.4))
        self.assertEqual((fields["time_usec"], fields["frame_id"], fields["child_frame_id"]), (12_500_000, 20, 12))
        self.assertAlmostEqual(math.sqrt(sum(fields["pose_covariance"][i] for i in (0, 6, 11))), .1)

    def test_offset_moves_only_the_message(self):
        output, current = Output(), estimate()
        output.offset = np.array([10., -5.])
        fields = output.message(1., (0, 0, 0), current)
        self.assertEqual((fields["x"], fields["y"]), (11., -3.))
        np.testing.assert_array_equal(current.position, [1., 2.])

    def test_unusable_estimates_are_marked_bad(self):
        for bad in (None, estimate(quality=-1), estimate(velocity_known=False)):
            self.assertEqual(Output().message(1., (0, 0, 0), bad)["quality"], -1)


class ParameterTest(unittest.TestCase):
    def link(self, **changes):
        values = dict(AHRS_EKF_TYPE=3, EK3_ENABLE=1, EK3_SRC2_POSXY=6, EK3_SRC2_VELXY=6, EK3_SRC2_POSZ=1, EK3_SRC2_VELZ=0,
                      EK3_SRC2_YAW=1, VISO_TYPE=1, VISO_QUAL_MIN=50, VISO_POS_X=0., VISO_POS_Y=0., VISO_POS_Z=.08) | changes

        async def get(name):
            return values[name]
        return SimpleNamespace(system=SimpleNamespace(param=SimpleNamespace(get_param_int=get, get_param_float=get)))

    def test_only_a_complete_setup_is_accepted(self):
        asyncio.run(check_vision_parameters(self.link(), (0., 0., .08)))
        for wrong in (dict(EK3_SRC2_VELXY=0), dict(VISO_TYPE=3), dict(VISO_QUAL_MIN=0), dict(VISO_POS_Z=0.)):
            with self.assertRaisesRegex(RuntimeError, next(iter(wrong))):
                asyncio.run(check_vision_parameters(self.link(**wrong), (0., 0., .08)))


class LiveLoopTest(unittest.TestCase):
    """Plays a session into the live loop on a simulated clock."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        cls.session = make_session(cls.folder, length=1.5)
        cls.config = PipelineConfig(calibration=cls.folder / "camera.json")
        cls.rows, cls.sent, cls.runtime = asyncio.run(cls.play(stop_images_after=3.8))
        cls.recorded = cls.folder / "live"

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    @classmethod
    async def play(cls, stop_images_after):
        lines = lambda name: [json.loads(r) for r in (cls.session / name).read_text().splitlines()]
        events = [(m["received_monotonic_ns"], 0, m) for m in lines("telemetry.jsonl")]
        start = json.loads((cls.session / "session.json").read_text())["host_start_monotonic_ns"]
        events += [(f["host_received_monotonic_ns"], 1, f) for f in lines("frames.jsonl")
                   if f["host_received_monotonic_ns"] < start + stop_images_after * 1e9]
        now = [start / 1e9]
        sent, states = [], []
        waiting, before = None, 0

        async def send(name, fields):
            sent.append((now[0], name, fields))

        recorder = Recorder(cls.folder / "live", now[0])
        runtime = FlowRuntime(FlowPipeline(cls.config), send=send, recorder=recorder, clock=lambda: now[0])
        task = asyncio.create_task(runtime.run())
        for stamp, kind, item in sorted(events, key=lambda e: e[:2]):
            while now[0] < stamp / 1e9:
                now[0] = min(stamp / 1e9, now[0] + .02)
                await asyncio.sleep(.001)
            if kind:
                before = runtime.counts["frames"]
                item = {k: v for k, v in item.items() if k not in ("image", "armed_at_capture")} | dict(
                    jpeg=(cls.session / item["image"]).read_bytes())
                runtime.add_frame(item)
                waiting = item["sensor_timestamp_ns"] / 1e9
            else:
                runtime.receive(item["message"], item["fields"], stamp / 1e9)
            # Let the estimate finish so this test does not depend on computer speed. An image
            # can also become ready later, when the next attitude message arrives.
            for _ in range(1000):
                if waiting is None or not runtime.pipeline.ready(waiting) or runtime.counts["frames"] != before:
                    break
                await asyncio.sleep(.002)
            states.append((now[0] - start / 1e9, runtime.state))
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        recorder.close()
        return states, sent, runtime

    def test_replaying_the_recording_gives_the_live_answer(self):
        again, _ = replay(self.recorded, Options(calibration=self.config.calibration, include_disarmed=True, wait_ms=60))
        flow = [json.loads(r) for r in (self.recorded / "flow.jsonl").read_text().splitlines()]
        self.assertGreater(len(flow), 20)
        self.assertEqual(len(flow), len(again))
        for a, b in zip(flow, again):
            self.assertAlmostEqual(a["north_m"], b["north_m"], delta=.01)
            self.assertAlmostEqual(a["east_m"], b["east_m"], delta=.01)

    def test_the_fc_never_hears_silence(self):
        times = [t for t, _, _ in self.sent]
        self.assertLess(max(np.diff(times)), .3)

    def test_the_fc_regularly_gets_an_undelayed_message(self):
        undelayed = [t for t, _, f in self.sent if abs(t - f["time_usec"] / 1e6) < .001 and f["quality"] == -1]
        self.assertLess(max(np.diff(undelayed)), 1.3)

    def test_missing_images_are_reported_as_lost(self):
        self.assertEqual(self.rows[-1][1], LOST)
        self.assertEqual(self.sent[-1][2]["quality"], -1)
        self.assertEqual(self.runtime.steady_for(), 0.)

    def test_nothing_is_sent_by_default(self):
        runtime = FlowRuntime(FlowPipeline(self.config))
        self.assertIsNone(runtime.send)


if __name__ == "__main__":
    unittest.main()
