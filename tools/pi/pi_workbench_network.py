"""Measure one authorized Pi-to-PC SSH data path after bench workloads finish."""

import os
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', default=os.environ.get('X500_PI', 'pi@raspberrypi.local'))
    parser.add_argument('--key', type=Path, default=Path(os.environ.get('X500_PI_KEY', Path.home()/'.ssh/x500_pi')))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.target.startswith('-'):
        parser.error('Use a user@host SSH target.')
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=4', '-o', 'Compression=no']
    if args.key.is_file():
        ssh += ['-i', str(args.key)]
    ssh.append(args.target)
    control, rates = [], []
    for _ in range(5):
        start = perf_counter()
        subprocess.run([*ssh, 'true'], capture_output=True, timeout=10, check=True)
        control.append((perf_counter()-start)*1000)
    for _ in range(3):
        start = perf_counter()
        result = subprocess.run([*ssh, 'dd if=/dev/zero bs=1M count=16 status=none'],
                                capture_output=True, timeout=25, check=True)
        if len(result.stdout)!=16*2**20:
            raise RuntimeError('The benchmark transfer did not deliver 16 MiB.')
        rates.append(16/(perf_counter()-start))
    result = dict(status='completed', scope='Current local network; all timings include SSH handshake.',
                  control_connect_ms=control, control_median_ms=median(control),
                  transfer_mib_s=rates, transfer_median_mib_s=median(rates))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
