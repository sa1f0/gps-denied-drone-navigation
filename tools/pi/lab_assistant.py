"""X500 lab menu for recording, diagnostics and campus flight tests."""
import argparse
from datetime import datetime
import math
from pathlib import Path
import socket
import subprocess
import sys

# The lab kit also installs this file as tools/x500_gui_menu.py, one folder higher.
ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'localnav').is_dir()), Path.cwd())
OPTIONS = {
    "1": "Camera photo",
    "2": "Five-second camera recording",
    "3": "FC diagnostic report (props off)",
    "4": "Stationary barometer recording (props off)",
    "5": "Show network address",
    "6": "Stationary focus/exposure check",
    "7": "FC monitor + telemetry recording",
    "8": "Camera + FC dataset (save frames while armed) + live view",
    "9": "Camera-only dataset + live view",
    "10": "Bench preflight and link timing",
    "11": "Bench pre-arm with GPS lock",
    "12": "Bench pre-arm without GPS lock",
    "13": "GUIDED square (2 x 2 m)",
    "14": "GUIDED out and back",
}


def run(args, timeout=None):
    try:
        return subprocess.run(args, cwd=ROOT, timeout=timeout).returncode
    except (OSError, subprocess.TimeoutExpired) as exc:
        print('Stopped:', exc)
        return 1


def serial_address():
    devices = sorted(Path('/dev/serial/by-id').glob('*'))
    if not devices:
        print('No USB serial device found. Check the data cable and FC power.')
        return None
    for n, device in enumerate(devices, 1):
        print(f'{n}. {device.name}')
    try:
        choice = int(input('Select the FC device number: '))
        if not 1 <= choice <= len(devices):
            raise ValueError()
        speed = int(input('Connection baud rate [115200; confirm for this FC]: ') or '115200')
        if speed <= 0:
            raise ValueError()
    except ValueError:
        print('Invalid choice; nothing connected.')
        return None
    return f'serial://{devices[choice-1]}:{speed}'


def run_action(choice, *, focus=None, seconds=120, planned_altitude=1.5, distance=2.0, record_camera=False,
               selected_address=None, include_disarmed=False, exposure_us=None, analogue_gain=1.):
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if choice == '5':
        return run(['hostname', '-I'])
    if choice == '1':
        output = ROOT / 'output/lab_camera' / stamp
        output.mkdir(parents=True)
        print('Saving to', output)
        return run(['rpicam-still', '--nopreview', '--timeout', '5000',
                    '--width', '1280', '--height', '720', '--autofocus-mode', 'auto',
                    '--metadata', str(output / 'metadata.json'), '--metadata-format', 'json',
                    '--output', str(output / 'photo.jpg')], timeout=20)
    if choice == '6':
        print('Keep the camera and textured target still during the focus test.')
        return run([sys.executable, str(Path(__file__).resolve().with_name('check_camera_sharpness.py')), '--output',
                    f'output/lab_focus/{stamp}'], timeout=60)

    address = None
    if choice in ('3', '4', '7', '8', '10', '11', '12', '13', '14'):
        address = selected_address or serial_address()
        if address is None:
            return 1
    if choice in ('2', '8', '9') and focus is None:
        try:
            focus = float(input('Measured fixed LensPosition (blank cancels): '))
            if not math.isfinite(focus) or focus < 0:
                raise ValueError()
        except ValueError:
            print('Cancelled. Choose focus at the working distance first.')
            return 1

    if choice in ('10', '11', '12'):
        return run([sys.executable, '-m', 'localnav.x500_preflight', '--address', address,
                    '--planned-altitude', str(planned_altitude),
                    '--gps-condition', {'10': 'any', '11': 'locked', '12': 'unlocked'}[choice]])
    if choice in ('13', '14'):
        args = [sys.executable, '-m', 'localnav.x500_guided', '--address', address,
                '--pattern', 'square' if choice == '13' else 'line',
                '--height', str(planned_altitude), '--distance', str(distance)]
        if record_camera:
            args.append('--record-camera')
            if focus is not None:
                args += ['--focus', str(focus)]
        return run(args)
    if choice in ('7', '8', '9'):
        recorder = Path(__file__).resolve().with_name('record_flight_dataset.py')
        args = [sys.executable, str(recorder), '--seconds', str(seconds),
                '--output', f'output/datasets/{stamp}']
        args += ['--address', address] if address else ['--camera-only']
        if choice in ('8', '9'):
            args += ['--camera', '--lens-position', str(focus)]
            if exposure_us is not None:
                args += ['--exposure-us', str(exposure_us), '--analogue-gain', str(analogue_gain)]
        if choice == '8' and include_disarmed:
            args.append('--include-disarmed')
        print('Use the live view while the SSH tunnel is active. Ctrl+C ends the session.')
        return run(args)
    if choice == '2':
        return run([sys.executable, str(Path(__file__).resolve().with_name('capture_pi_dataset.py')), '--seconds', '5',
                    '--width', '1280', '--height', '720', '--fps', '20',
                    '--lens-position', str(focus), '--output', f'output/lab_camera/{stamp}'], timeout=20)

    print('Run these diagnostics with the propellers removed.')
    if choice == '3':
        return run([sys.executable, '-m', 'localnav.companion', 'doctor',
                    '--address', address, '--seconds', '10'])
    print('Keep the aircraft stationary for the 60-second settling period.')
    return run([sys.executable, '-m', 'localnav.companion', 'barometer',
                '--address', address, '--seconds', str(seconds), '--warmup', '60'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=OPTIONS, help='Run one action directly from the laptop launcher')
    parser.add_argument('--focus', type=float)
    parser.add_argument('--seconds', type=int, default=120)
    parser.add_argument('--planned-altitude', type=float, default=1.5)
    parser.add_argument('--distance', type=float, default=2.0)
    parser.add_argument('--record-camera', action='store_true')
    args = parser.parse_args()
    if not 5 <= args.seconds <= 900 or not 0.1 <= args.planned_altitude <= 10:
        parser.error('Use a 5–900 second recording and a 0.1–10 m altitude reference')
    if args.focus is not None and (not math.isfinite(args.focus) or args.focus < 0):
        parser.error('Focus must be finite and nonnegative')
    options = dict(focus=args.focus, seconds=args.seconds, planned_altitude=args.planned_altitude,
                   distance=args.distance, record_camera=args.record_camera)
    if args.action:
        return run_action(args.action, **options)
    print('X500 lab menu')
    print('Pi:', socket.gethostname(), '\nProject:', ROOT)
    while True:
        print('\n'.join(['', *(f'{number} {label}' for number, label in OPTIONS.items()), '0 Exit']))
        choice = input('Choose: ').strip()
        if choice == '0':
            return 0
        if choice in OPTIONS:
            run_action(choice, **options)
        else:
            print('Choose one of the displayed numbers.')


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print('\nMenu closed.')
        raise SystemExit(130)
