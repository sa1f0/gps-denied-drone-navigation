"""Measure direct luma processing, exposure and telemetry replay on the bench."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, Full, Queue
import subprocess
import sys
import tempfile
from threading import Event
import time

from pi_workbench_jobs import metrics, publish

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class BenchGuard:
    def __init__(self):
        self.next_sample = 0.
        self.hot = 0
        self.samples = []

    def sample(self):
        now = time.monotonic()
        if now < self.next_sample:
            return
        self.next_sample = now+2.
        temp = int(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000
        flags = int(subprocess.check_output(['vcgencmd','get_throttled'], text=True, timeout=2).split('=')[-1],16)
        self.samples.append(dict(temp_c=temp, flags=flags))
        self.hot = self.hot+1 if temp>=88 else 0
        if self.hot>=2 or temp>=90 or flags&1:
            raise RuntimeError(f'Bench stopped by temperature or power guard at {temp:.1f} °C (0x{flags:x}).')


def camera_fast_path(output, seconds, lens):
    import cv2
    from libcamera import controls
    import numpy as np
    from picamera2 import Picamera2
    from localnav.tracking import PlanarTracker

    cv2.setNumThreads(1)
    flow_queue, jpeg_queue = Queue(maxsize=2), Queue(maxsize=4)
    stop, flow_stop = Event(), Event()
    guard = BenchGuard()
    width, height = 640, 360
    clock = time.CLOCK_BOOTTIME
    camera = Picamera2()
    camera.configure(camera.create_video_configuration(main={'size': (1280,720), 'format':'RGB888'},
        lores={'size': (width,height), 'format':'YUV420'}, controls={'FrameRate':20,
            'AfMode':controls.AfModeEnum.Manual, 'LensPosition':lens}, queue=False))

    def queued_items(queue, ending):
        while not ending.is_set() or not queue.empty():
            try:
                yield queue.get(timeout=.1)
            except Empty:
                pass

    def process_flow():
        trackers = {name:PlanarTracker() for name in ('luma','jpeg')}
        age = {name:[] for name in trackers}
        elapsed = {name:[] for name in trackers}
        valid = {name:0 for name in trackers}
        for method, frame, stamp in queued_items(flow_queue, flow_stop):
            start = time.perf_counter()
            valid[method] += trackers[method].update_gray(frame)
            elapsed[method].append((time.perf_counter()-start)*1000)
            if isinstance(stamp, int):
                delay = (time.clock_gettime_ns(clock)-stamp)/1e6
                if 0<=delay<15000:
                    age[method].append(delay)
        return {name:dict(accepted_tracking=valid[name], first_row_exposure_to_flow_ms=metrics(age[name]),
                          compute_ms=metrics(elapsed[name])) for name in trackers}

    def write_images(folder):
        sizes = []
        consumer_drops = 0
        try:
            for frame, stamp, use_for_flow in queued_items(jpeg_queue, stop):
                ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY,95])
                if not ok:
                    raise RuntimeError('JPEG encoding failed')
                path = folder/f'{len(sizes):05d}.jpg'
                path.write_bytes(jpeg.tobytes())
                sizes.append(jpeg.size)
                if use_for_flow:
                    decoded = cv2.imread(str(path))
                    smaller = cv2.resize(decoded, (width,height), interpolation=cv2.INTER_AREA)
                    luma = cv2.cvtColor(smaller, cv2.COLOR_BGR2GRAY)
                    try:
                        flow_queue.put_nowait(('jpeg',luma,stamp))
                    except Full:
                        consumer_drops += 1
        finally:
            flow_stop.set()
        return sum(sizes), len(sizes), consumer_drops

    def camera_frame(flow):
        request = camera.capture_request()
        try:
            luma = request.make_array('lores')[:height,:width].copy() if flow else None
            return request.make_array('main'), luma, request.get_metadata()
        finally:
            request.release()

    count = flow_drops = jpeg_drops = 0
    stamps, exposure_records = [], []
    started = False
    try:
        camera.start()
        started = True
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary, ThreadPoolExecutor(max_workers=2) as pool:
            flow = pool.submit(process_flow)
            writer = pool.submit(write_images, Path(temporary))
            begin = time.monotonic()
            end = begin+2*seconds
            try:
                while time.monotonic() < end:
                    guard.sample()
                    if flow.done():
                        flow.result()
                    if writer.done():
                        writer.result()
                    # Interleave both methods in half-run blocks to avoid comparing different light levels.
                    direct = int((time.monotonic()-begin)/(seconds/2))%2==0
                    sampled = count%2==0
                    image, luma, metadata = camera_frame(sampled and direct)
                    stamp = metadata.get('SensorTimestamp')
                    if isinstance(stamp,int):
                        stamps.append(stamp)
                    try:
                        jpeg_queue.put_nowait((image, stamp, sampled and not direct))
                    except Full:
                        jpeg_drops += 1
                    if luma is not None:
                        try:
                            flow_queue.put_nowait(('luma',luma,stamp))
                        except Full:
                            flow_drops += 1
                    count += 1
            finally:
                stop.set()
            total_bytes, files, jpg_flow_drops = writer.result()
            timings = flow.result()
            del image, luma
        settings = [(None,None),(8000,4.),(4000,4.),(2000,4.)]
        for shutter, gain in settings:
            command = {'AeEnable':shutter is None}
            if shutter is not None:
                command.update(ExposureTime=shutter,AnalogueGain=gain)
            camera.set_controls(command)
            levels, shadows, recorded = [],[],[]
            for i in range(38):
                guard.sample()
                request = camera.capture_request()
                try:
                    if i>=20:
                        luma = request.make_array('lores')[:height,:width]
                        data = request.get_metadata()
                        levels.append(float(np.median(luma)))
                        shadows.append(float(np.mean(luma<32)))
                        recorded.append(data.get('ExposureTime',0))
                finally:
                    request.release()
            exposure_records.append(dict(requested_shutter_us=shutter, requested_gain=gain,
                actual_exposure_us=metrics(recorded), median_luma=metrics(levels), fraction_luma_below_32=metrics(shadows)))
        frame_span = (stamps[-1]-stamps[0])/1e9 if len(stamps)>1 else None
        if not frame_span:
            raise RuntimeError('Missing intervals in the direct camera test.')
        publish(output, dict(status='completed', sensor_fps=(len(stamps)-1)/frame_span,
                  camera_frames=count, jpeg_files=files, jpeg_bytes=total_bytes, jpeg_queue_drops=jpeg_drops,
                  flow_queue_drops=flow_drops, jpeg_flow_queue_drops=jpg_flow_drops, flow=timings['luma'],
                  matched_jpeg_control=timings['jpeg'], exposure=exposure_records,
                  peak_temp_c=max(item['temp_c'] for item in guard.samples)))
    finally:
        if started:
            camera.stop()
        camera.close()


def telemetry_replay(output, recording):
    from localnav.dataset import TelemetryStore, frame_record

    span = 45_000_000_000
    frame_interval = 50_000_000
    stamp0 = None
    guard = BenchGuard()
    count = malformed = 0
    history = TelemetryStore()
    attach_ms = []
    work_started = time.perf_counter()
    attached_names = set()
    with recording.open(encoding='utf-8') as stream:
        for line in stream:
            guard.sample()
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            stamp = row.get('received_monotonic_ns')
            if not isinstance(stamp,int):
                continue
            if stamp0 is None:
                next_frame = stamp0 = stamp
            if stamp-stamp0>span:
                break
            while stamp > next_frame:
                start = time.perf_counter()
                item = frame_record(history, {'host_received_monotonic_ns':next_frame}, 'bench_frame.jpg', None)
                json.dumps(item, allow_nan=False)
                attach_ms.append((time.perf_counter()-start)*1000)
                attached_names.update(item['telemetry'])
                next_frame += frame_interval
            history.observe(row['message'], row['fields'], stamp)
            count += 1
    if not attach_ms:
        raise RuntimeError('No publishable telemetry was found.')
    publish(output, dict(status='completed', messages=count, would_attach_frames=len(attach_ms),
            samples_virtual_seconds=len(attach_ms)/20, wall_seconds=time.perf_counter()-work_started,
            attach_and_serialize_ms=metrics(attach_ms), topic_count=len(attached_names), malformed=malformed,
            scope='Recorded arrivals replayed in memory. Physical serial latency and sensor sync require a connected Pixhawk.'))


def vector_search(output):
    import numpy as np
    try:
        import faiss
    except ImportError:
        faiss = None

    if faiss:
        faiss.omp_set_num_threads(1)
    guard = BenchGuard()
    rng = np.random.default_rng(7741)
    results = []
    for count in (9, 1000, 10000):
        guard.sample()
        gallery = rng.standard_normal((count,512), dtype=np.float32)
        gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
        query = gallery[np.linspace(0,count-1,8,dtype=int)]
        index = faiss.IndexFlatIP(512) if faiss else None
        if index:
            index.add(gallery)
        timings = dict(dot=[], faiss=[])
        agreements = 0
        for source in np.tile(query,(5,1)):
            start = time.perf_counter()
            scores = gallery @ source
            # Use a stable full sort, matching current field replay.
            ranked = np.argsort(-scores, kind='stable')[:5]
            timings['dot'].append((time.perf_counter()-start)*1000)
            if index:
                start = time.perf_counter()
                _, identifiers = index.search(source[None], 5)
                timings['faiss'].append((time.perf_counter()-start)*1000)
                agreements += np.array_equal(ranked, identifiers[0])
        results.append(dict(references=count, vector_array_mib=gallery.nbytes/2**20,
                            numpy_ms=metrics(timings['dot']), faiss_ms=metrics(timings['faiss']),
                            matching_top5=agreements if index else None))
    publish(output, dict(status='completed', faiss_available=faiss is not None, results=results,
                         scope='Generated embeddings, exact vector search timing only.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='job', required=True)
    camera = sub.add_parser('camera')
    camera.add_argument('output', type=Path)
    camera.add_argument('--seconds', type=int, default=15, choices=(15,25))
    camera.add_argument('--lens', type=float, default=1.)
    telemetry = sub.add_parser('telemetry')
    telemetry.add_argument('output', type=Path)
    telemetry.add_argument('recording', type=Path)
    index = sub.add_parser('vector-search')
    index.add_argument('output', type=Path)
    kwargs = vars(parser.parse_args())
    job = kwargs.pop('job')
    if kwargs['output'].exists():
        parser.error('Choose a new output file.')
    {'camera':camera_fast_path,'telemetry':telemetry_replay,'vector-search':vector_search}[job](**kwargs)


if __name__=='__main__':
    main()
