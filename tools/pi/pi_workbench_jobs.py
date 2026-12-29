"""Bounded Linux bench jobs used by pi_workbench.py."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median, quantiles
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


MIB = 1024 * 1024


def metrics(values):
    if not values:
        return {'count': 0}
    return {'count': len(values), 'median': median(values),
            'p95': quantiles(values, n=20, method='inclusive')[-1] if len(values) > 1 else values[0],
            'max': max(values)}


def publish(path, data):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def storage(output, size_mib):
    block = bytes(range(256)) * (MIB // 256)
    expected = sha256()
    write_rates = []
    with tempfile.NamedTemporaryFile(prefix='storage_check_', dir=output.parent) as stream:
        for offset in range(0, size_mib, 8):
            span = min(8, size_mib-offset)
            start = time.perf_counter()
            for index in range(span):
                chunk = bytes([(index+offset) % 256]) + block[1:]
                stream.write(chunk)
                expected.update(chunk)
            stream.flush()
            os.fsync(stream.fileno())
            write_rates.append(span/(time.perf_counter()-start))
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        stream.seek(0)
        start = time.perf_counter()
        observed = sha256()
        for chunk in iter(lambda: stream.read(MIB), b''):
            observed.update(chunk)
        read_rate = size_mib/(time.perf_counter()-start)
    if observed.digest() != expected.digest():
        raise RuntimeError('Storage checksum mismatch')
    publish(output, dict(verified_mib=size_mib, read_mib_s=read_rate, write_mib_s=metrics(write_rates),
                         min_write_mib_s=min(write_rates), checksum=observed.hexdigest()))


def hash_worker(end):
    data = bytes(range(256)) * (8*MIB//256)
    expected = sha256(data).digest()
    count = 0
    while time.monotonic() < end:
        if sha256(data).digest() != expected:
            raise RuntimeError('CPU checksum mismatch')
        count += 1
    return count*8


def compute(output, seconds, workers):
    end = time.monotonic()+seconds
    with mp.Pool(workers) as pool:
        jobs = [pool.apply_async(hash_worker, (end,)) for _ in range(workers)]
        block = bytearray(256*MIB)
        view = memoryview(block)
        memory_passes = 0
        while time.monotonic() < end:
            pattern = bytes([(memory_passes+213) % 256]) * MIB
            expected = sha256(pattern).digest()
            for start in range(0, len(block), MIB):
                view[start:start+MIB] = pattern
            for start in range(0, len(block), MIB):
                if sha256(view[start:start+MIB]).digest() != expected:
                    raise RuntimeError('Memory checksum mismatch')
            memory_passes += 1
        verified = [job.get() for job in jobs]
    publish(output, dict(hash_workers=workers, check_seconds=seconds, cpu_mib_by_worker=verified,
                         memory_mib=256, memory_passes=memory_passes))


def fixture_frames(directory, limit=24):
    import cv2

    paths = sorted(directory.glob('*.jpg'))
    paths = paths[len(paths)//3:len(paths)//3+limit]
    frames = [cv2.imread(str(path)) for path in paths]
    if len(frames) < 4 or any(frame is None for frame in frames):
        raise RuntimeError('A fixture directory with at least four readable images is required.')
    return frames


class MatchWork:
    def __init__(self, model, reference, threads=2, spinning=True):
        import cv2
        from localnav.feature_matching import flann, trained_flann
        from localnav.field_registration import root_features
        from localnav.retrieval import Encoder

        self.encoder = Encoder(model, threads=threads, spinning=spinning)
        self.sift = cv2.SIFT_create(nfeatures=3200, contrastThreshold=.015)
        self.reference_points, self.reference = root_features(reference, self.sift)
        if self.reference is None or len(self.reference) < 16:
            raise RuntimeError('The fixture reference needs at least 16 descriptors.')
        self.reference_index = trained_flann(self.reference)
        self.matcher = flann()

    def run(self, image, cached):
        import cv2
        import numpy as np
        from localnav.feature_matching import indexed_ratio_matches, trained_flann
        from localnav.field_registration import mutual_ratio_matches, project, root_features

        start = time.perf_counter()
        self.encoder(image)
        encoded = time.perf_counter()
        points, query = root_features(image, self.sift)
        described = time.perf_counter()
        matches = []
        if query is not None and len(query) >= 2:
            if cached:
                matches = indexed_ratio_matches(trained_flann(query), self.reference_index, query, self.reference)
            else:
                matches = mutual_ratio_matches(self.matcher, query, self.reference)
        matched = time.perf_counter()
        inliers, center = 0, None
        if len(matches) >= 16:
            q = np.float32([points[item.queryIdx].pt for item in matches])
            r = np.float32([self.reference_points[item.trainIdx].pt for item in matches])
            warp, mask = cv2.findHomography(q, r, cv2.USAC_MAGSAC, 3., maxIters=3000, confidence=.995)
            if warp is not None and mask is not None and np.isfinite(warp).all():
                inliers = int(mask.sum())
                center = project([((image.shape[1]-1)/2, (image.shape[0]-1)/2)], warp)[0].tolist()
        finished = time.perf_counter()
        return dict(total_ms=(finished-start)*1000, encoder_ms=(encoded-start)*1000,
                    features_ms=(described-encoded)*1000, matching_ms=(matched-described)*1000,
                    fitting_ms=(finished-matched)*1000, keypoints=len(points), matches=len(matches),
                    inliers=inliers, center=center)


def timed_encoder(frames, model, threads, spinning, pause):
    from localnav.retrieval import Encoder

    encoder = Encoder(model, threads=threads, spinning=spinning)
    for frame in frames[:2]:
        encoder(frame)
    start_cpu = time.process_time()
    latency = []
    for frame in frames:
        start = time.perf_counter()
        encoder(frame)
        latency.append((time.perf_counter()-start)*1000)
        if pause:
            time.sleep(pause)
    return dict(threads=threads, spinning=spinning, idle_after_call_s=pause, latency_ms=metrics(latency),
                process_cpu_ms_per_call=(time.process_time()-start_cpu)*1000/len(frames))


def profile(output, fixture, model, candidate):
    import cv2
    import numpy as np
    from PIL import Image
    from localnav.tracking import PlanarTracker

    cv2.setNumThreads(1)
    frames = fixture_frames(fixture)
    actual = frames[0]
    color = dict(strided=[], cvtcolor=[])
    for _ in range(16):
        for name, convert in [('strided', lambda x: x[:, :, ::-1]),
                              ('cvtcolor', lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2RGB))]:
            start = time.perf_counter()
            result = Image.fromarray(convert(actual)).resize((256, 256), Image.Resampling.BILINEAR)
            color[name].append((time.perf_counter()-start)*1000)
            if name == 'strided':
                reference = np.array(result)
            elif not np.array_equal(reference, np.array(result)):
                raise RuntimeError('The RGB conversion changed the encoder input image.')
    opencv = []
    for threads, width, height in [(1, 640, 360), (2, 640, 360), (1, 480, 270)]:
        cv2.setNumThreads(threads)
        tracker = PlanarTracker()
        small = [cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA) for frame in frames]
        results, latency = [], []
        for frame in small:
            start = time.perf_counter()
            results.append(tracker.update(frame))
            latency.append((time.perf_counter()-start)*1000)
        opencv.append(dict(threads=threads, width=width, height=height, latency_ms=metrics(latency[1:]),
                           valid_updates=sum(results), transitions=len(results)-1))
    cv2.setNumThreads(1)
    queries = frames[:8]
    profiles = [timed_encoder(queries, model, threads, False, 0.) for threads in (1, 2, 3, 4)]
    # Same call cadence in both orders limits bias from heat drifting over the test.
    profiles += [timed_encoder(queries, model, 2, spin, .35) for spin in (True, False, False, True)]
    work = MatchWork(model, actual, spinning=False)
    paired = []
    for index, frame in enumerate(queries):
        legacy = work.run(frame, cached=bool(index % 2))
        other = work.run(frame, cached=not bool(index % 2))
        fresh, cached = (other, legacy) if index % 2 else (legacy, other)
        paired.append(dict(fresh=fresh, cached=cached))
    result = dict(rgb_conversion_ms={k: metrics(v) for k, v in color.items()}, flow_profiles=opencv,
                  resnet_profiles=profiles, registration_ab=paired)
    if candidate and candidate.is_file():
        result['compact_profile'] = timed_encoder(queries, candidate, 2, False, 0.)
    publish(output, result)


def preview_poll(port, stop):
    statuses, images, failed = [], [], 0
    while not stop.wait(.5):
        for path, timings in [('state', statuses), ('frame.jpg', images)]:
            start = time.perf_counter()
            try:
                with urlopen(f'http://127.0.0.1:{port}/{path}', timeout=1) as response:
                    response.read()
                timings.append((time.perf_counter()-start)*1000)
            except (URLError, TimeoutError):
                failed += 1
    return dict(status_ms=metrics(statuses), image_ms=metrics(images), connection_or_startup_errors=failed)


def live(output, capture, fixture, model, port, tuned, dense):
    import cv2
    from threading import Event
    from localnav.tracking import PlanarTracker

    cv2.setNumThreads(1)
    frames = fixture_frames(fixture)
    match = MatchWork(model, frames[0], spinning=not tuned)
    match.run(frames[0], cached=tuned)
    output.with_suffix('.ready').touch()
    manifest = capture / 'frames.jsonl'
    start = time.monotonic()
    while not manifest.exists():
        if time.monotonic()-start > 25:
            raise RuntimeError('Camera recorder did not create a frame manifest.')
        time.sleep(.05)
    clock_id = time.CLOCK_BOOTTIME
    tracker = PlanarTracker()
    flow_ms, sensor_ms, host_ms, map_results = [], [], [], []
    stop_preview = Event()
    with ThreadPoolExecutor(max_workers=2) as executor, manifest.open(encoding='utf-8') as stream:
        viewer = executor.submit(preview_poll, port, stop_preview)
        pending = None
        candidate_slots, busy, polls_without_frame, empty_picture, tracking_ok, invalid_sensor = (0,)*6
        map_due = slot = time.monotonic()
        last_frame_time = slot
        try:
            while True:
                time.sleep(max(0., slot-time.monotonic()))
                slot = max(slot+.1, time.monotonic())
                newest = None
                while True:
                    position = stream.tell()
                    line = stream.readline()
                    if not line.endswith('\n'):
                        stream.seek(position)
                        break
                    newest = json.loads(line)
                if newest is None:
                    polls_without_frame += 1
                    if (capture/'summary.json').is_file():
                        break
                    if time.monotonic()-last_frame_time > 15:
                        raise RuntimeError('Camera recorder stopped publishing frames.')
                    continue
                last_frame_time = time.monotonic()
                image = cv2.imread(str(capture/newest['image']))
                if image is None:
                    empty_picture += 1
                    continue
                resize = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
                start_flow = time.perf_counter()
                tracking_ok += tracker.update(resize)
                flow_ms.append((time.perf_counter()-start_flow)*1000)
                done_mono = time.monotonic_ns()
                host_ms.append((done_mono-newest['host_received_monotonic_ns'])/1e6)
                stamp = newest['sensor_timestamp_ns']
                sensor_age = (time.clock_gettime_ns(clock_id)-stamp)/1e6 if isinstance(stamp, int) else None
                if sensor_age is not None and 0. <= sensor_age < 15_000.:
                    sensor_ms.append(sensor_age)
                else:
                    invalid_sensor += 1
                if pending is not None and pending.done():
                    map_results.append(pending.result())
                    pending = None
                if time.monotonic() >= map_due:
                    candidate_slots += 1
                    map_due += 1
                    if pending is None:
                        query = frames[candidate_slots % len(frames)] if dense else image
                        pending = executor.submit(match.run, query, tuned)
                    else:
                        busy += 1
            if pending is not None:
                map_results.append(pending.result())
        finally:
            stop_preview.set()
    publish(output, dict(flow_frames=len(flow_ms), flow_tracking_valid=tracking_ok, empty_picture=empty_picture,
                         invalid_sensor_timestamps=invalid_sensor, polls_without_frame=polls_without_frame,
                         flow_compute_ms=metrics(flow_ms), host_receive_to_flow_ms=metrics(host_ms),
                         first_row_exposure_to_flow_ms=metrics(sensor_ms), match_slots=candidate_slots,
                         busy_match_ticks=busy, map_results=len(map_results),
                         map_input='prerecorded dense fixture' if dense else 'live camera frames',
                         map_compute_ms=metrics([result['total_ms'] for result in map_results]),
                         map_matching_ms=metrics([result['matching_ms'] for result in map_results]),
                         preview_loopback=viewer.result()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='job', required=True)
    for job in ('storage', 'compute', 'profile', 'live'):
        options = sub.add_parser(job)
        options.add_argument('output', type=Path)
        if job in ('profile', 'live'):
            options.add_argument('--fixture', type=Path, required=True)
            options.add_argument('--model', type=Path, required=True)
        if job == 'storage':
            options.add_argument('--size-mib', type=int, default=128, choices=(32, 128))
        if job == 'compute':
            options.add_argument('--seconds', type=int, default=60, choices=(10, 60))
            options.add_argument('--workers', type=int, default=3, choices=(1, 2, 3))
        if job == 'profile':
            options.add_argument('--candidate', type=Path)
        if job == 'live':
            options.add_argument('--capture', type=Path, required=True)
            options.add_argument('--port', type=int, default=8799)
            options.add_argument('--tuned', action='store_true')
            options.add_argument('--dense', action='store_true')
    args = vars(parser.parse_args())
    action = {'storage': storage, 'compute': compute, 'profile': profile, 'live': live}[args.pop('job')]
    action(**args)


if __name__ == '__main__':
    main()
