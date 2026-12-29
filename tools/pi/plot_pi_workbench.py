"""Plot sampled temperature and clock speed across a completed Pi workbench run."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    health = [json.loads(line) for line in (args.folder/'pi_health.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    run = json.loads((args.folder/'pi_status.json').read_text(encoding='utf-8-sig'))
    minute = lambda when: (when-run['started_at'])/60
    x = np.array([minute(row['unix_s']) for row in health])
    temperatures = np.array([row['temp_c'] for row in health])
    clocks = [row['arm_ghz'] for row in health]
    throttled = np.array([row['throttled'] for row in health], dtype=bool)
    result = dict(samples=len(health), peak_c=float(temperatures.max()), temperature_p95_c=float(np.percentile(temperatures,95)),
                  throttle_samples=int(throttled.sum()), undervoltage_samples=sum(row['undervoltage'] for row in health),
                  free_gib_min=min(row['disk_gib'] for row in health), memory_mib_min=min(row['memory_mib'] for row in health),
                  voltage_spot_range=[min(r['volts'] for r in health if r['volts'] is not None),
                                      max(r['volts'] for r in health if r['volts'] is not None)])
    (args.folder/'pi_health_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(11.5,6.2), layout='constrained')
    bounds = [minute(stage['started_at']) for stage in run['stages'] if 'started_at' in stage]
    times = [stage for stage in run['stages'] if 'started_at' in stage and 'ended_at' in stage]
    phases = {'idle':'Idle','storage':'SD','camera':'Camera','profile':'Profile','live':'Live','soak':'15-minute soak',
              'compute':'CPU / RAM','recovery':'Recovery'}
    top = axes[0].secondary_xaxis('top')
    middle = [(minute(stage['started_at'])+minute(stage['ended_at']))*.5 for stage in times]
    top.set_xticks(middle, [phases[stage['id']] for stage in times])
    top.tick_params(axis='x', length=0, labelsize=10, pad=5)
    plt.setp(top.get_xticklabels(), rotation=34, ha='left', rotation_mode='anchor')
    top.spines['top'].set_visible(False)
    for bound in bounds[1:]:
        for axis in axes:
            axis.axvline(bound, color='#cedbdc', linewidth=.8, zorder=0)
    axes[0].plot(x,temperatures,color='#176b5d',label='CPU temperature',linewidth=1.5)
    axes[0].scatter(x[throttled],temperatures[throttled],s=9,color='#a83a28',label='Active throttling sample',zorder=3)
    axes[0].axhline(run['guard_temperature_c'],color='#687274',linestyle='--',linewidth=1,label='Bench cutoff')
    axes[0].set_ylabel('CPU temperature (°C)')
    axes[0].set_ylim(float(temperatures.min()-2), float(max(temperatures.max(),run['guard_temperature_c'])+1.5))
    axes[0].legend(loc='lower right', frameon=False)
    axes[1].plot(x,clocks,color='#365486',linewidth=1.25)
    axes[1].set(ylabel='Measured ARM clock (GHz)',xlabel='Minutes since the suite started',ylim=(1.2,2.55))
    for axis in axes:
        axis.grid(axis='y', color='#d5e2e2', linewidth=.8)
        axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Raspberry Pi 5 workbench · no cooler, case removed', fontsize=16, fontweight='bold')
    figure.savefig(args.folder/'thermal_profile.png', dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
