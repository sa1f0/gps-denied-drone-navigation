"""Run and monitor a stationary Raspberry Pi performance suite over SSH."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

from pi_workbench_jobs import metrics, publish


STAGES = [
    ('idle', 'Idle and power baseline'), ('storage', 'microSD integrity and throughput'),
    ('camera', 'Camera only at 720p / 20 fps'), ('profile', 'Encoder and feature-matching profiles'),
    ('live', 'Live camera, preview and processing'), ('soak', 'Sustained recording and vision'),
    ('compute', 'CPU and memory verification'), ('recovery', 'Cooldown and recovery'),
    ('pixhawk', 'Physical flight-controller link'),
]


class GuardStop(RuntimeError):
    pass


def firmware(*args):
    return subprocess.check_output(['vcgencmd', *args], text=True, timeout=2).strip()


def electrical_sample():
    for line in firmware('pmic_read_adc').splitlines():
        if 'EXT5V_V' in line:
            return float(line.split('=')[-1].removesuffix('V'))
    return None


def camera_summary(directory):
    summary = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
    timing = [json.loads(line) for line in (directory/'frames.jsonl').open(encoding='utf-8')]
    stamps = [row['sensor_timestamp_ns'] for row in timing if isinstance(row['sensor_timestamp_ns'], int)]
    gaps = [(b-a)/1e6 for a, b in zip(stamps, stamps[1:])]
    exposures = [row['metadata'].get('ExposureTime') for row in timing]
    return dict(frames=summary['frames_saved'], queue_drops=summary['camera_queue_dropped'],
                intervals_ms=metrics(gaps), gaps_over_75_ms=sum(value > 75 for value in gaps),
                sensor_fps=(len(gaps)*1000/sum(gaps)) if gaps and sum(gaps)>0 else None,
                exposure_us=metrics([value for value in exposures if isinstance(value, (float, int))]),
                image_bytes=sum(item.stat().st_size for item in (directory/'frames').glob('*.jpg')),
                camera_stopped=summary['camera_stopped'])


class Workbench:
    def __init__(self, args):
        self.args = args
        self.output = args.output
        self.python = Path(sys.executable)
        self.job = Path(__file__).with_name('pi_workbench_jobs.py')
        self.model = args.project / 'weights/onnx/drone.onnx'
        if not self.model.exists():  # A Pi set up before the folders were reorganised.
            self.model = args.project / 'onnx/drone.onnx'
        self.capture_model = ['--model', str(self.model), '--fixture', str(args.fixture)]
        self.boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        self.running = []
        self.hot = 0
        self.health = []
        self.state = dict(status='running', started_at=time.time(), current=None,
                          guard_temperature_c=args.temperature_limit, note=args.note,
                          stages=[dict(id=key, name=name, state='pending') for key, name in STAGES])

    def save(self):
        self.state['updated_at'] = time.time()
        publish(self.output/'status.json', self.state)

    def sample(self, stage, guarded=True):
        temp = int(Path('/sys/class/thermal/thermal_zone0/temp').read_text()) / 1000
        flags = int(firmware('get_throttled').split('=')[-1], 16)
        arm_ghz = int(firmware('measure_clock', 'arm').split('=')[-1])/1e9
        memory = Path('/proc/meminfo').read_text().splitlines()
        available_mib = int(next(line for line in memory if line.startswith('MemAvailable:')).split()[1])/1024
        free_gib = shutil.disk_usage(self.output).free / 2**30
        volts = electrical_sample() if len(self.health)%5 == 0 else self.health[-1]['volts']
        row = dict(unix_s=time.time(), stage=stage, temp_c=temp, arm_ghz=arm_ghz, flags=flags,
                   throttled=bool(flags&4), undervoltage=bool(flags&1), memory_mib=available_mib,
                   disk_gib=free_gib, volts=volts, load=os.getloadavg()[0])
        self.health.append(row)
        with (self.output/'health.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row)+'\n')
        self.state['health'] = row
        self.state['peak_temp_c'] = max(temp, self.state.get('peak_temp_c', temp))
        self.state['recent'] = self.health[-100:]
        self.save()
        if guarded:
            self.hot = self.hot+1 if temp >= self.args.temperature_limit else 0
            if temp >= 90 or self.hot>=2:
                raise GuardStop(f'Temperature stop at {temp:.1f} °C')
            if flags&1:
                raise GuardStop('Firmware reported current undervoltage')
            if free_gib<10:
                raise GuardStop('Free space fell below 10 GiB')
            if available_mib<512:
                raise GuardStop('Available memory fell below 512 MiB')
            if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != self.boot_id:
                raise GuardStop('The Pi rebooted during the run')
        return row

    def wait_health(self, stage, seconds, guarded=True):
        until = time.monotonic()+seconds
        while time.monotonic() < until:
            self.sample(stage, guarded=guarded)
            time.sleep(min(3, max(0, until-time.monotonic())))

    def spawn(self, name, argv):
        log_path = self.output/f'{name}.log'
        with log_path.open('w', encoding='utf-8') as log:
            log.write(shlex.join(str(value) for value in argv)+'\n')
            log.flush()
            child = subprocess.Popen(argv, cwd=self.args.project, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=os.environ | {'OPENBLAS_NUM_THREADS': '1'})
        self.running.append(child)
        return child

    def wait_children(self, stage, children, timeout):
        deadline = time.monotonic()+timeout
        while True:
            codes = [child.poll() for child in children]
            error = next((code for code in codes if code not in (None, 0)), None)
            if error is not None:
                raise RuntimeError(f'A worker exited with code {error}; see the {stage} logs.')
            if None not in codes:
                return
            if time.monotonic()>deadline:
                raise RuntimeError(f'{stage} exceeded its time limit; see its logs.')
            self.sample(stage)
            time.sleep(3)

    def stop_children(self):
        children = [child for child in self.running if child.poll() is None]
        for child in children:
            try:
                os.killpg(child.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        deadline = time.monotonic()+8
        for child in children:
            try:
                child.wait(timeout=max(0, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()

    def run_job(self, stage, timeout, *argv):
        path = self.output/f'{stage}.json'
        child = self.spawn(stage, [self.python, '-B', '-u', self.job, stage, path, *argv])
        self.wait_children(stage, [child], timeout)
        return json.loads(path.read_text(encoding='utf-8'))

    def recorder(self, stage, seconds, preview):
        folder = self.output/stage
        argv = [self.python, '-B', '-u', self.args.recorder, '--camera-only', '--lens-position',
                str(self.args.focus), '--seconds', str(seconds), '--output', folder]
        argv += ['--preview-port', '8799'] if preview else ['--no-preview']
        return self.spawn(stage, argv)

    def live(self, stage, seconds, dense):
        path = self.output/f'{stage}.json'
        argv = [self.python, '-B', '-u', self.job, 'live', path, '--capture', self.output/stage,
                *self.capture_model, '--tuned']
        if dense:
            argv.append('--dense')
        worker = self.spawn(f'{stage}_worker', argv)
        deadline = time.monotonic()+35
        while not path.with_suffix('.ready').exists():
            if worker.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError(f'Vision did not start; see {stage}_worker.log.')
            self.sample(stage)
            time.sleep(2)
        camera = self.recorder(stage, seconds, preview=True)
        self.wait_children(stage, [camera, worker], seconds+30)
        return dict(camera=camera_summary(self.output/stage),
                    vision=json.loads(path.read_text(encoding='utf-8')))

    def stage(self, key):
        quick = self.args.soak_seconds<60
        if key in ('idle','recovery'):
            begin = len(self.health)
            self.wait_health(key, 6 if quick else 45, guarded=(key=='idle'))
            rows = self.health[begin:]
            return dict(temperature_c=metrics([row['temp_c'] for row in rows]), last_c=rows[-1]['temp_c'])
        if key == 'storage':
            return self.run_job(key, 70, '--size-mib', '32' if quick else '128')
        if key == 'camera':
            seconds = 12 if quick else 45
            child = self.recorder(key, seconds, preview=False)
            self.wait_children(key, [child], seconds+18)
            return camera_summary(self.output/key)
        if key == 'profile':
            candidate = self.args.candidate
            extra = ['--candidate', candidate] if candidate and candidate.is_file() else []
            return self.run_job(key, 150, *self.capture_model, *extra)
        if key == 'live':
            return self.live(key, 14 if quick else 75, dense=False)
        if key == 'soak':
            return self.live(key, self.args.soak_seconds, dense=True)
        if key == 'compute':
            return self.run_job(key, 80, '--seconds', '10' if quick else '60',
                                '--workers', str(self.args.hash_workers))
        return None

    def run(self):
        self.save()
        for item in self.state['stages']:
            key = item['id']
            if key == 'pixhawk':
                item.update(state='unavailable', detail='Physical Pixhawk/serial timing requires a connected flight controller.')
                continue
            if self.args.only and key not in self.args.only:
                item.update(state='omitted', detail='Outside this run’s selected stages.')
                continue
            self.state['current'] = item['name']
            item.update(state='running', started_at=time.time())
            self.save()
            try:
                item['result'] = self.stage(key)
            except GuardStop as error:
                item.update(state='stopped', detail=str(error), ended_at=time.time())
                self.state.update(status='stopped', reason=str(error))
                self.stop_children()
                self.save()
                self.wait_health('recovery', 30, guarded=False)
                break
            except KeyboardInterrupt:
                item.update(state='stopped', detail='Stopped by operator', ended_at=time.time())
                self.stop_children()
                self.state.update(status='stopped', reason='Stopped by operator')
                break
            except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as error:
                self.stop_children()
                item.update(state='failed', detail=str(error))
            else:
                item['state'] = 'completed'
            item['ended_at'] = time.time()
            self.save()
        if self.state['status']=='running':
            failed = any(item['state']=='failed' for item in self.state['stages'])
            self.state['status'] = 'completed with errors' if failed else 'completed'
        elif self.state['status']=='stopped':
            for item in self.state['stages']:
                if item['state']=='pending':
                    item.update(state='skipped', detail='The suite stopped before this stage.')
        self.state['current'] = None
        self.save()


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--recorder', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--temperature-limit', type=float, default=88.)
    parser.add_argument('--soak-seconds', type=int, default=900)
    parser.add_argument('--hash-workers', type=int, choices=(1,2,3), default=3,
                        help='CPU hash workers concurrent with one memory verifier')
    parser.add_argument('--focus', type=float, default=1.)
    parser.add_argument('--only', nargs='+', choices=[name for name,_ in STAGES[:-1]])
    parser.add_argument('--note', default='Stationary bench with the case removed; no flight controller.')
    args = parser.parse_args()
    if not 80<=args.temperature_limit<=88 or not 10<=args.soak_seconds<=1800:
        parser.error('Use a temperature limit of 80–88 °C and a soak of 10–1800 seconds.')
    for name in ('project', 'recorder', 'fixture', 'output', 'candidate'):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (args.output.parent/'.pi_workbench.lock').open('a', encoding='utf-8') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('A bench suite is already running under this output directory.')
        args.output.mkdir(exist_ok=False)
        signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
        suite = Workbench(args)
        try:
            suite.run()
        finally:
            suite.stop_children()


if __name__ == '__main__':
    main()
