"""The live map, the lens calibration and the flight report behind the app. No Pi or Pixhawk needed."""
import asyncio
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools/mapping")]
from localnav.flight_report import make_report
from localnav.flow_pipeline import Lens, PipelineConfig
from localnav.flow_station import Emitter, Station
from localnav.lens_calibration import BOARD, ENOUGH, Collector, board_points, finish, save
from localnav.station_map import StationMap
from slam_bench import make_floor, view
from test_flow_station import FakeCamera, FakeLink

SIZE = 1280, 720
LENS = np.array([[985., 0, 652], [0, 985., 351], [0, 0, 1.]])
BENT = np.array([.09, -.16, .001, -.0008, 0.])


def board_picture(turn, move):
    """The chessboard as this lens would see it."""
    cell = 60
    flat = np.full(((BOARD[1] + 3) * cell, (BOARD[0] + 3) * cell), 235, np.uint8)
    for y in range(BOARD[1] + 1):
        for x in range(BOARD[0] + 1):
            if (x + y) % 2 == 0:
                flat[(y + 1) * cell:(y + 2) * cell, (x + 1) * cell:(x + 2) * cell] = 20
    # Flat picture to board units: its first inner corner is the origin.
    to_board = np.array([[1 / cell, 0, -2 + .5 / cell], [0, 1 / cell, -2 + .5 / cell], [0, 0, 1.]])
    pose = np.column_stack([cv2.Rodrigues(np.float64(turn))[0][:, :2], move])
    straight = cv2.warpPerspective(flat, LENS @ pose @ to_board, SIZE, borderValue=90)
    # For each pixel of the bent picture, look up where it lies in the straight one.
    x, y = np.meshgrid(np.arange(SIZE[0], dtype=np.float32), np.arange(SIZE[1], dtype=np.float32))
    source = cv2.undistortPoints(np.stack([x.ravel(), y.ravel()], 1).reshape(-1, 1, 2), LENS, BENT, P=LENS).reshape(SIZE[1], SIZE[0], 2)
    return cv2.GaussianBlur(cv2.remap(straight, source.astype(np.float32), None, cv2.INTER_LINEAR, borderValue=90), (0, 0), 1.2)


class LensTest(unittest.TestCase):
    def test_a_known_lens_is_recovered(self):
        rng, collector = np.random.default_rng(2), Collector()
        middle = board_points().mean(0)
        for i in range(60):
            turn = rng.uniform([-.6, -.6, -.2], [.6, .6, .2])
            far = rng.uniform(13, 20)
            aim = np.array([rng.uniform(-.42, .42) * far, rng.uniform(-.2, .2) * far, far])
            image = board_picture(turn, aim - cv2.Rodrigues(turn)[0] @ middle)
            collector.add(image)
            report = collector.add(image)       # The second look shows that it was held still.
            if report["ready"]:
                break
        self.assertTrue(report["ready"], report)
        self.assertGreaterEqual(report["photos"], ENOUGH)
        json.dumps(report)
        result = finish(collector.views, SIZE)
        self.assertTrue(result["passed"], result["checks"])
        self.assertLess(abs(result["camera_matrix"][0][0] / LENS[0, 0] - 1), .006)
        edge = np.float32([[40, 40], [1240, 680], [40, 680], [640, 30]]).reshape(-1, 1, 2)
        true = cv2.undistortPoints(edge, LENS, BENT)
        found = cv2.undistortPoints(edge, np.array(result["camera_matrix"]), np.array(result["distortion"]))
        self.assertLess(985 * np.abs(true - found).max(), 6)

    def test_moving_or_missing_boards_are_not_taken(self):
        collector = Collector()
        self.assertFalse(collector.add(np.full(SIZE[::-1], 90, np.uint8))["seen"])
        middle = board_points().mean(0)
        for i in range(3):
            report = collector.add(board_picture((0., 0, 0), np.array([i * 1.5, 0, 16.]) - middle))
        self.assertEqual(report["photos"], 0)

    def test_an_older_file_is_kept(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "calibration/camera.json"
            self.assertIsNone(save(dict(a=1), path))
            kept = save(dict(a=2), path)
            self.assertEqual(json.loads((path.parent / kept).read_text()), dict(a=1))
            self.assertEqual(json.loads(path.read_text()), dict(a=2))


def true_views(count=20):
    """Corners this lens would see, with a little noise. Much faster than drawing the pictures."""
    rng, middle, views = np.random.default_rng(1), board_points().mean(0), []
    while len(views) < count:
        far = rng.uniform(11, 20)
        aim = np.array([rng.uniform(-.3, .3) * far, rng.uniform(-.15, .15) * far, far])
        corners = cv2.projectPoints(board_points() - middle, rng.uniform(-.5, .5, 3), aim, LENS, BENT)[0].reshape(-1, 2)
        if (corners > 5).all() and (corners < np.array(SIZE) - 5).all():
            views.append(np.float32(corners + rng.normal(0, .1, corners.shape)))
    return views


class MapTest(unittest.IsolatedAsyncioTestCase):
    async def test_draws_and_saves_a_map(self):
        floor, events = make_floor(1), []
        world = StationMap(lambda kind, **f: events.append((kind, json.loads(json.dumps(f)))), PipelineConfig(hfov_deg=66.), metric=False, height_m=1.2)
        for i in range(30):
            jpeg = cv2.imencode(".jpg", view(floor, .05 * i, 0., 1.2, 0.))[1].tobytes()
            await world.add(dict(jpeg=jpeg, host_received_monotonic_ns=round((100 + i / 10) * 1e9), sensor_timestamp_ns=None))
            await asyncio.sleep(.07)
        with TemporaryDirectory() as folder:
            name, picture = await asyncio.to_thread(world.save, folder)
            details = json.loads((Path(folder) / name / "map.json").read_text())
        await asyncio.to_thread(world.close)
        self.assertIsNone(world.problem)
        places = [f for kind, f in events if kind == "map_place"]
        self.assertTrue(places[-1]["known"])
        self.assertLess(abs(places[-1]["north"] - 1.35), .15)
        self.assertEqual(len(places[-1]["outline"]), 4)
        self.assertIn("map_picture", [kind for kind, _ in events])
        self.assertIsNotNone(cv2.imdecode(np.frombuffer(picture, np.uint8), 1))
        self.assertGreater(len(details["path_north_east_m"]), 10)


class StationToolsTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.events = []
        self.station = Station(lambda kind, **f: self.events.append((kind, f)), folder.name, make_camera=FakeCamera)

    def errors(self):
        return [f["text"] for kind, f in self.events if kind == "error"]

    async def test_map_and_calibration_need_a_camera_and_locked_focus(self):
        await self.station.handle(dict(do="map", on=True))
        await self.station.handle(dict(do="save_map"))
        await self.station.handle(dict(do="camera", on=True, settings={}))
        await self.station.handle(dict(do="calibrate", on=True))
        self.assertEqual(["Start the camera" in self.errors()[0], "Start the map" in self.errors()[1], "focus" in self.errors()[2]], [True] * 3)
        self.assertIsNone(self.station.collector)

    async def test_calibration_results_reach_the_screen_and_the_file(self):
        """The whole way: photos, Finish, the text sent over Wi-Fi, every result on screen, Save, the file."""
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            self.skipTest("Needs PySide6.")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/station"))
        from station_ui.lens_window import LensWindow
        from station_ui.widgets import CheckRow
        app, sent, saved, lines = QApplication.instance() or QApplication([]), [], [], []
        window = LensWindow(lambda action, **f: sent.append(dict(do=action, **f)), lambda: 66., lambda: saved.append(True))

        async def deliver():
            """Carry every waiting message both ways, as text, like the real link."""
            for message in sent[:]:
                sent.remove(message)
                await self.station.handle(json.loads(json.dumps(message)))
            await asyncio.sleep(.1)
            received, lines[:] = [json.loads(line) for line in lines], []
            for event in received:
                if event["kind"] in ("calibrated", "calibration_saved", "error"):
                    window.on_event(event)
            return received

        self.station.emit = Emitter(lines.append)
        self.addCleanup(self.station.emit.close)
        with TemporaryDirectory() as folder:
            self.station.calibration_file = Path(folder) / "calibration/camera.json"
            await self.station.handle(dict(do="camera", on=True, settings=dict(lens_position=.67)))
            window.show()
            window.start()
            await deliver()
            self.station.collector.views, self.station.collector.size = true_views(), SIZE
            window.finish()
            received = await deliver()
            result = next(e for e in received if e["kind"] == "calibrated")
            self.assertTrue(all(c["ok"] is True for c in result["checks"]), result)
            self.assertEqual(len(window.findChildren(CheckRow)), 5)
            self.assertTrue(window.save_button.isVisible())
            window.save_button.click()
            await deliver()
            self.assertEqual(saved, [True])
            self.assertFalse(window.isVisible())
            data = json.loads(self.station.calibration_file.read_text(encoding="utf-8"))
        self.assertTrue(data["passed"])
        self.assertEqual((data["image_size"], data["lens_position"]), (list(SIZE), .67))
        self.assertLess(abs(data["camera_matrix"][0][0] / LENS[0, 0] - 1), .006)
        await deliver()
        await self.station.close()
        del app

    async def test_a_calibration_is_corrected_for_the_focus_in_flight(self):
        """Measured on our camera: 1.4% less zoom at focus 0.67 than at 2.99."""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            save(dict(image_size=list(SIZE), camera_matrix=LENS.tolist(), distortion=BENT.tolist(), lens_position=2.99), path)
            config = dict(calibration=str(path))
            await self.station.handle(dict(do="camera", on=True, settings=dict(lens_position=.67)))
            far = Lens(self.station.pipeline_config(config), SIZE).full
            await self.station.handle(dict(do="camera", on=True, settings=dict(lens_position=2.99)))
            same = Lens(self.station.pipeline_config(config), SIZE).full
            replay = Lens(PipelineConfig(calibration=path), SIZE).full
        np.testing.assert_allclose(same, LENS)
        np.testing.assert_allclose(replay, LENS)
        self.assertAlmostEqual(far[0, 0] / LENS[0, 0], .9864, places=3)
        self.assertEqual((far[0, 2], far[1, 2]), (LENS[0, 2], LENS[1, 2]))
        await self.station.close()

    async def test_a_cut_off_calibration_carries_on(self):
        camera = dict(do="camera", on=True, settings=dict(lens_position=.67))
        await self.station.handle(camera)
        await self.station.handle(dict(do="calibrate", on=True))
        views = true_views(14)
        for corners in views[:13]:
            self.station.collector.size = SIZE
            self.station.collector._take(corners)
        self.station.collector.keep(self.station.unfinished, .67)
        self.assertEqual(list(self.station.unfinished.parent.glob("*.part")), [])

        async def after_a_restart(lens=.67, **options):
            events = []
            other = Station(lambda kind, **f: events.append((kind, f)), self.station.output, make_camera=FakeCamera)
            await other.handle(camera | dict(settings=dict(lens_position=lens)))
            await other.handle(dict(do="calibrate", on=True, **options))
            collector = other.collector
            await other.close()
            return collector, [f for kind, f in events if kind == "calibration"]

        collector, told = await after_a_restart()
        self.assertEqual((len(collector.views), told[0]["photos"], collector.tilted()), (13, 13, self.station.collector.tilted()))
        self.assertIn("13 photos", told[0]["words"])
        np.testing.assert_array_equal(collector.cells, self.station.collector.cells)
        np.testing.assert_allclose(collector.views[4], views[4])
        self.assertEqual(len((await after_a_restart(lens=.9))[0].views), 0)      # Another focus is another lens.
        whole = self.station.unfinished.read_text()
        self.station.unfinished.write_text(whole[:500])                            # A damaged file is ignored.
        self.assertEqual(len((await after_a_restart())[0].views), 0)
        self.station.unfinished.write_text(whole)
        self.assertEqual(len((await after_a_restart(fresh=True))[0].views), 0)
        self.assertFalse(self.station.unfinished.exists())
        await self.station.close()

    async def test_photos_are_written_down_as_they_are_taken(self):
        await self.station.handle(dict(do="camera", on=True, settings=dict(lens_position=.67)))
        await self.station.handle(dict(do="calibrate", on=True))
        middle = board_points().mean(0)
        picture = cv2.imencode(".png", board_picture((0., 0, 0), np.array([0, 0, 16.]) - middle))[1].tobytes()
        for _ in range(2):
            self.station._look_for_board(dict(jpeg=picture), self.station.collector)
        self.assertEqual(self.errors(), [])
        self.assertEqual(len(json.loads(self.station.unfinished.read_text())["views"]), 1)
        await self.station.close()

    async def test_numbers_from_numpy_stay_numbers_on_the_wire(self):
        lines = []
        emit = Emitter(lines.append)
        emit("x", good=np.bool_(False), size=np.float32(.5), count=np.int64(3), row=np.arange(2))
        emit.close()
        self.assertEqual(json.loads(lines[0]), dict(kind="x", good=False, size=.5, count=3, row=[0, 1]))

    async def test_a_failed_save_keeps_the_older_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            save(dict(a=1), path)
            with self.assertRaises(TypeError):
                save(dict(a=object()), path)
            self.assertEqual(json.loads(path.read_text()), dict(a=1))

    async def test_preparing_a_flight_stops_the_map(self):
        await self.station.handle(dict(do="camera", on=True, settings=dict(lens_position=.67)))
        self.station.link = FakeLink()
        await self.station.handle(dict(do="map", on=True, config={}))
        self.assertTrue(self.station.state()["map"])
        await self.station.handle(dict(do="prepare", plan=dict(pattern="hover", height_m=1.5, distance_m=2, hold_s=10)))
        self.assertFalse(self.station.state()["map"])
        self.station.mission_task.cancel()
        await asyncio.gather(self.station.mission_task, return_exceptions=True)
        await self.station.close()

    async def test_no_map_during_a_mission(self):
        self.station.mission = object()
        for action in (dict(do="map", on=True), dict(do="calibrate", on=True), dict(do="report", name="x")):
            await self.station.handle(action)
        self.assertEqual(len(self.errors()), 3)
        self.station.mission = None

    async def test_report_names_stay_inside_the_recordings(self):
        await self.station.handle(dict(do="report", name="../../elsewhere"))
        self.assertIn("no flight data", self.errors()[0])


class ReportTest(unittest.TestCase):
    def write(self, folder, silent=(20, 24)):
        rows, flow = [], []
        add = lambda t, name, **f: rows.append(dict(message=name, received_monotonic_ns=round(t * 1e9), fields=f))
        for i in range(600):
            t = i / 10
            flying = 5 <= t <= 55
            north = max(0., min(2., .2 * (t - 10)))
            add(t, "LOCAL_POSITION_NED", x=north, y=0., z=-1.5 if flying else 0.)
            if not silent[0] < t < silent[1]:
                add(t, "DISTANCE_SENSOR", orientation=25, current_distance=150, min_distance=10, max_distance=300)
            if i % 10 == 0:
                add(t, "HEARTBEAT", autopilot=3, base_mode=128 if flying else 0)
                add(t, "SYS_STATUS", voltage_battery=16000 - 10 * i // 6)
            flow.append(dict(seconds=t, quality=90, north_m=north + (.1 if t > 28 else 0.) + 7., east_m=3., resets=0))
        add(30, "STATUSTEXT", severity=2, text="Potential Thrust Loss (1)")
        add(31, "STATUSTEXT", severity=6, text="just information")
        (folder / "telemetry.jsonl").write_text("\n".join(map(json.dumps, rows)))
        (folder / "flow.jsonl").write_text("\n".join(map(json.dumps, flow)))
        (folder / "events.jsonl").write_text("\n".join(json.dumps(dict(t=t, event=e)) for t, e in ((25, "holding on vision"), (45, "landing"))))
        (folder / "result.json").write_text(json.dumps(dict(landed_and_disarmed=True, held_s=20.)))

    def test_the_numbers_are_right(self):
        with TemporaryDirectory() as folder:
            self.write(Path(folder))
            report = json.loads(json.dumps(make_report(folder)))
        shown = {r["name"]: r for r in report["rows"]}
        self.assertAlmostEqual(report["max_height_m"], 1.5, 1)
        self.assertEqual(shown["Vision against GPS"]["value"], "0.10 m typical, 0.10 m at 95%")
        self.assertIn("0.00 m", shown["Moved during the vision hold"]["value"])
        self.assertFalse(shown["Height sensor worked"]["ok"])
        self.assertEqual(sum("Thrust Loss" in w for w in report["warnings"]), 1)
        self.assertFalse(any("information" in w for w in report["warnings"]))

    def test_a_search_says_what_it_found(self):
        from localnav.flight_report import crosshair
        states = [dict(t=20., state="FOUND"), dict(t=40., state="DONE")]
        result = dict(vision_started_s=5., search=dict(state="DONE", place_ne_m=[1.2, -.5], states=states))
        self.assertEqual(crosshair(result), ("Crosshair", "Found after 15 s, 1.20 m north and 0.50 m west of where the search began", True))
        self.assertEqual(crosshair(dict(search=dict(state="MISSING", place_ne_m=None)))[1], "None in the whole area")
        self.assertEqual(crosshair(dict(search=dict(state="SEARCHING", place_ne_m=None)))[1], "Not found before the flight ended")

    def test_an_empty_recording_says_so(self):
        with TemporaryDirectory() as folder, self.assertRaisesRegex(RuntimeError, "no Pixhawk position"):
            make_report(folder)


if __name__ == "__main__":
    unittest.main()
