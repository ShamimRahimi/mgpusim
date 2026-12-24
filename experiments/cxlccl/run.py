#!/usr/bin/env python3
"""Reproducible deterministic sweeps. Uses only the Python standard library."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import platform
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
POLICIES = [('eager', 0), ('bounded_eager', 0), ('lookahead', 1),
            ('lookahead', 2), ('lookahead', 4)]


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def scenarios(base, full):
    yield 'validation', dict(base, iterations=3)
    for count, compute in itertools.product([1, 2, 4, 8, 16, 32], [0, 500, 5000]):
        size = 65536
        yield 'chunk_compute', dict(base, message_bytes=size, chunk_count=count,
                                   chunk_bytes=0, compute_ns=compute,
                                   staging_bytes=4*((size+count-1)//count))
    for count in [1, 2, 4, 8, 16, 32]:
        # Explicit decimal 1 GB per producer, not total AllGather output volume.
        yield 'paper_1GB', dict(base, message_bytes=1_000_000_000,
                               device_bytes=128_000_000_000, block_bytes=16_000_000,
                               chunk_count=count, functional=False,
                               staging_bytes=4*((1_000_000_000+count-1)//count))
    if not full:
        return
    for slots in [1, 2, 4, 8]:
        yield 'buffers', dict(base, staging_slots=slots,
                              staging_bytes=slots*((base['message_bytes']+7)//8))
    for ranks, devices, channels, switch in itertools.product(
            [2, 3, 6], [6, 12], [1, 2], [10e9, 80e9]):
        yield 'contention', dict(base, ranks=ranks, devices=devices,
                                 dma_channels=channels, switch_bps=switch)
    for bandwidth in [5e9, 10e9, 20e9, 40e9]:
        yield 'device_bandwidth', dict(base, read_bps=bandwidth,
                                       write_bps=bandwidth,
                                       device_aggregate_bps=1.5*bandwidth)
    yield 'delayed_producer', dict(base, producer_delay_ns=[20000, 0, 5000])
    yield 'producer_consumer', dict(base, workload='producer_consumer', ranks=2,
                                    devices=4)


def flatten(case, index, result):
    config = result['config']
    peak = result['peak']
    for iteration in result['iterations']:
        ranks = iteration['ranks']
        row = {'case': case, 'scenario_id': index, 'policy': config['policy'],
               'tiering': config['tiering'], 'reuse_count': config['reuse_count'],
               'prefetch_distance': config['prefetch_distance'],
               'chunk_count': config['chunk_count'], 'compute_ns': config['compute_ns'],
               'message_bytes': config['message_bytes'], 'ranks': config['ranks'],
               'devices': config['devices'], 'dma_channels': config['dma_channels'],
               'switch_bps': config['switch_bps'], 'staging_slots': config['staging_slots'],
               'hbm_bytes': config['hbm_bytes'],
               'generation': iteration['generation'],
               'collective_ns': iteration['collective_ns'],
               'end_to_end_ns': iteration['end_to_end_ns'],
               'peak_time_ns': peak['peak_time_ns'],
               'compute_bound_ns': peak['compute_bound_ns'],
               'comm_bound_ns': peak['comm_bound_ns'],
               'peak_bottleneck': peak['bottleneck'],
               'peak_throughput_gbps': peak['peak_throughput_gbps'],
               'peak_efficiency': iteration['peak_efficiency'],
               'switch_utilization': iteration['switch_utilization'],
               'payload_verified': iteration['payload_verified']}
        for metric in ['idle_ns', 'data_stall_ns', 'read_dma_sum_ns', 'overlap_ns',
                       'prefetch_issued', 'prefetch_completed', 'prefetch_before_demand',
                       'useful_prefetch', 'late_prefetch', 'wasted_prefetch',
                       'direct_chunks', 'staged_chunks', 'direct_accesses',
                       'staged_accesses', 'promotions', 'capacity_fallbacks',
                       'reduced_chunks', 'reduction_contributions',
                       'near_memory_contributions']:
            row[metric] = sum(rank[metric] for rank in ranks)
        row['peak_staging_bytes'] = max(rank['peak_staging_bytes'] for rank in ranks)
        row['peak_staging_slots'] = max(rank['peak_staging_slots'] for rank in ranks)
        row['peak_hbm_bytes'] = max(rank['peak_hbm_bytes'] for rank in ranks)
        row['mean_dma_utilization'] = sum(rank['dma_utilization'] for rank in ranks)/len(ranks)
        row['mean_staging_bytes'] = sum(rank['mean_staging_bytes'] for rank in ranks)/len(ranks)
        row['mean_hbm_bytes'] = sum(rank['mean_hbm_bytes'] for rank in ranks)/len(ranks)
        chunks = sum(rank['remote_chunks'] for rank in ranks)
        row['prefetch_hit_rate'] = row['prefetch_before_demand']/chunks if chunks else 0
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Refuse replacement: preserve every experimental run.
    targets = [args.output/name for name in ['results.jsonl', 'summary.csv', 'provenance.json']]
    if any(path.exists() for path in targets):
        raise SystemExit('Output already exists; choose a new --output directory')
    provenance = {'mgpusim_head': command('git', 'rev-parse', 'HEAD'),
                  'working_tree': command('git', 'status', '--short'),
                  'go': command('go', 'version'), 'python': platform.python_version(),
                  'command': 'python3 experiments/cxlccl/run.py'+(' --full' if args.full else ''),
                  'full': args.full, 'source_sha256': {}}
    # Git HEAD alone cannot reproduce an uncommitted experiment.
    for folder in ['amd/benchmarks/cxlccl', 'amd/timing/cxlccl/research', 'amd/samples/cxlccl']:
        for path in sorted((ROOT/folder).glob('*.go')):
            provenance['source_sha256'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    provenance['source_sha256']['experiments/cxlccl/run.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []
    with tempfile.TemporaryDirectory(prefix='cxl-ccl-experiment-') as temp:
        binary = str(Path(temp)/'cxlccl')
        subprocess.run(['go', 'build', '-mod=readonly', '-o', binary, './amd/samples/cxlccl'], cwd=ROOT, check=True)
        base = json.loads(command(binary, '-defaults'))
        with targets[0].open('x') as raw:
            for index, (case, config) in enumerate(scenarios(base, args.full)):
                reference = None
                for policy, distance in POLICIES:
                    actual = dict(config, policy=policy, prefetch_distance=distance)
                    config_path = Path(temp)/'config.json'
                    config_path.write_text(json.dumps(actual))
                    result = json.loads(command(binary, '-config', str(config_path)))
                    digests = [it.get('output_sha256') for it in result['iterations']]
                    if policy == 'eager':
                        reference = digests
                    elif digests != reference:
                        raise RuntimeError(f'Output differs in {case}/{index}/{policy}/{distance}')
                    raw.write(json.dumps({'case': case, 'scenario_id': index, **result})+'\n')
                    rows.extend(flatten(case, index, result))
    with targets[1].open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    targets[2].write_text(json.dumps(provenance, indent=2)+'\n')
    print(f'Wrote {len(rows)} iteration rows to {args.output}')


if __name__ == '__main__':
    main()
