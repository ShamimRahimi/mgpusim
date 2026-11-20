#!/usr/bin/env python3
"""Plot sweep comparisons using matplotlib; never infer hardware accuracy."""
import argparse
import csv
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.summary.open() as file:
        rows = list(csv.DictReader(file))
    selections = [('chunk_compute', compute) for compute in ['0', '500', '5000']]
    selections += [(case, None) for case in ['paper_1GB', 'buffers', 'contention', 'device_bandwidth']]
    for case, compute in selections:
        chosen = [r for r in rows if r['case'] == case and r['generation'] == '0']
        if compute is not None:
            chosen = [r for r in chosen if r['compute_ns'] == compute]
        if not chosen:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        groups = {}
        for r in chosen:
            key = r['policy'] + ('-'+r['prefetch_distance'] if r['policy'] == 'lookahead' else '')
            groups.setdefault(key, []).append(r)
        for style, (label, group) in enumerate(groups.items()):
            group.sort(key=lambda r: int(r['scenario_id']))
            field = {'buffers': 'staging_slots', 'paper_1GB': 'chunk_count',
                     'chunk_compute': 'chunk_count', 'device_bandwidth': 'scenario_id'}.get(case, 'scenario_id')
            x = [int(r[field]) for r in group]
            axes[0].plot(x, [float(r['end_to_end_ns'])/1000 for r in group], marker=['o', 's', '^', 'v', 'x'][style], linestyle=['-', '--', ':', '-.', '--'][style], label=label)
            axes[1].plot(x, [float(r['data_stall_ns'])/1000 for r in group], marker=['o', 's', '^', 'v', 'x'][style], linestyle=['-', '--', ':', '-.', '--'][style], label=label)
        for axis in axes:
            axis.set_xlabel({'buffers': 'HBM staging slots (bounded policies)',
                             'paper_1GB': 'Chunks per producer (1 decimal GB)',
                             'chunk_compute': 'Chunks per producer'}.get(
                                 case, 'Scenario ID (parameters in summary.csv)'))
            axis.set_xticks(x)
            axis.grid(alpha=.25)
        axes[0].set_ylabel('Compute-inclusive completion (microseconds)')
        axes[1].set_ylabel('Sum of rank data stalls (microseconds)')
        axes[0].legend(fontsize=8)
        name = case + ('_compute'+compute if compute is not None else '')
        fig.suptitle(name+' — architecture model, assumed parameters')
        fig.tight_layout()
        for suffix in ['png', 'svg']:
            target = args.output/f'{name}.{suffix}'
            if target.exists():
                raise SystemExit(f'Refusing to overwrite {target}')
            fig.savefig(target, dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    main()
