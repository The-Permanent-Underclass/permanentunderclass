"""Required Linux checks. A successful process alone is not execution evidence."""

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


SHARD = 'rt_filesystem_landlock_world_writable_shard'
LIVE_TEST = 'live_tor_public_pilot'
CUDA_CASES = {
    ('python.pu_worker.tests.test_gpu_and_dtype', 'test_cuda_split_precision_and_exact_replay[bf16]'),
    ('python.pu_worker.tests.test_gpu_and_dtype', 'test_cuda_split_precision_and_exact_replay[fp16]'),
    ('python.pu_worker.tests.test_gpu_and_dtype', 'test_cuda_long_prefix_peak_within_preflight'),
    ('python.pu_worker.tests.test_gpu_and_dtype', 'test_cuda_real_allocator_and_kv_release'),
    ('python.pu_worker.tests.test_gpu_lifecycle', 'test_sandboxed_cuda_allocator_on_free_and_abort[bf16]'),
    ('python.pu_worker.tests.test_gpu_lifecycle', 'test_sandboxed_cuda_allocator_on_free_and_abort[fp16]'),
}
SUITES = {
    'root': ('tests', {'test_llama_70b_gqa_full_context'}),
    'worker': ('python/pu_worker/tests', {
        'test_prefill_and_eight_cached_decode_steps',
        'test_qwen_mha_tied_weights_asymmetric_split_and_local_sampling',
    }),
    'diloco': ('python/pu_diloco/tests', {
        'test_multi_round_convergence_fp16_and_int8_with_lineage_reproducibility',
        'test_s9_duplicate_round_rejected_idempotently_across_restarts',
    }),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_pytest(report, required, *, cuda_available=None):
    passed = set()
    skipped = 0
    for case in ET.parse(report).findall('.//testcase'):
        name = case.get('name')
        require(name and case.find('failure') is None and case.find('error') is None,
                'invalid or unsuccessful pytest case')
        skip = case.find('skipped')
        if skip is None:
            passed.add(name)
            continue
        require((case.get('classname'), name) in CUDA_CASES and skip.get('type') == 'pytest.skip'
                and skip.get('message') == 'requires an NVIDIA CUDA device', 'unexpected pytest skip')
        if cuda_available is None:
            import torch
            cuda_available = torch.cuda.is_available()
        require(cuda_available is False, 'CUDA tests skipped despite available device')
        skipped += 1
    require(passed and required <= passed, f'empty suite or missing pytest cases: {sorted(required - passed)}')
    if skipped:
        print(f'GPU NOT TESTED: {skipped} CUDA cases skipped; no CUDA device available to PyTorch.')


def run_pytest(suite):
    if suite == 'full':
        paths = []
        required = set.union(*(tests for _, tests in SUITES.values()))
    else:
        path, required = SUITES[suite]
        paths = [path]
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / 'results.xml'
        subprocess.run([sys.executable, '-m', 'pytest', '-ra', f'--junitxml={report}', *paths], check=True)
        check_pytest(report, required)


def cargo_test(*args):
    command = ['cargo', 'test', '--locked', *args]
    print('+', *command, flush=True)
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    print(result.stdout, flush=True)
    result.check_returncode()
    return result.stdout


def libtest_passes(output):
    # Validate every summary, including those after the first successful target.
    counts = []
    for line in output.splitlines():
        if not line.startswith('test result:'):
            continue
        match = re.fullmatch(
            r'test result: ok\. ([0-9]+) passed; 0 failed; 0 ignored; 0 measured; '
            r'[0-9]+ filtered out; finished in [0-9]+(?:\.[0-9]+)?s', line)
        require(match, f'unsuccessful or malformed libtest summary: {line}')
        counts.append(int(match[1]))
    return counts


def check_target(output, name=None):
    # Cargo exits zero for an empty target and for a filter matching nothing.
    require(libtest_passes(output) == [1], 'expected exactly one successful libtest case')
    if name is not None:
        require(f'test {name} ... ok' in output.splitlines(), f'{name} did not run')


def rust():
    subprocess.run(['tor', '--version'], check=True)  # pu-net otherwise returns early
    output = cargo_test('--workspace')
    # Individual binaries and doctest targets can legitimately contain no tests.
    require(any(libtest_passes(output)), 'no passing workspace tests reported by libtest')
    require('test tests::live_c_tor_cookie_status_add_and_del_onion ... ok' in output.splitlines(),
            'offline C-Tor control test did not run')
    check_target(cargo_test('-p', 'pu-sandbox', '--test', 'redteam_issue_22', SHARD, '--', '--exact'))


def has_node(metadata):
    members = metadata['workspace_members']
    packages = {p['id']: p['name'] for p in metadata['packages']}
    require(members and set(members) == packages.keys(), 'incomplete workspace metadata')
    return 'pu-node' in packages.values()


def unique_fields(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), 'duplicate pilot field')
    return fields


def section(report, name):
    value = report.get(name)
    require(isinstance(value, dict), f'missing or invalid pilot section: {name}')
    return value


def check_counts(row, **counts):
    for key, expected in counts.items():
        require(type(row.get(key)) is int and row[key] == expected, f'invalid pilot count: {key}')


def number(row, key):
    value = row.get(key)
    # JSON booleans are not numbers. NaN/Infinity decode to float, not Decimal.
    require(type(value) in (int, Decimal), f'invalid pilot metric: {key}')
    return value


def logit_error(row):
    error = number(row, 'max_logit_linf')
    require(0 <= error <= Decimal('0.0001'), 'invalid logit error')
    return error


def check_recovery(arm):
    require(arm.get('matches_control') is True, 'fault output differs from control')
    check_counts(arm, lost_tokens=0, duplicated_tokens=0, loss_trials=0, leaked_workers=0)
    # Three primaries and three checkers, before and after replacement.
    workers = arm.get('workers_checked')
    require(type(workers) is int and workers >= 12, 'missing worker teardown checks')
    for key in ('detection_delay_ms', 'recovery_ms'):
        timing = section(arm, key)
        check_counts(timing, n=1)
        require(0 < number(timing, 'p50') <= number(timing, 'p95'), f'invalid {key}')
    replay = section(arm, 'replay')
    # This pilot injects after three prompt rows and three commits, over four layers.
    check_counts(replay, n=1, committed_rows=6, exact_layer_outputs=24)
    require(replay.get('comparison') == 'BLAKE3 of ordered verified layer tensors',
            'missing exact layer replay')


def check_pilot(path, earliest_ns):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= 65536
            and info.st_mtime_ns >= earliest_ns, 'invalid or stale pilot report')
    report = json.loads(path.read_bytes(), object_pairs_hook=unique_fields, parse_float=Decimal)
    require(isinstance(report, dict) and report.get('evidence_tag') == 'MEASURED'
            and report.get('transport') == 'private C-Tor v3' and report.get('separate_client_tor') is True
            and report.get('complete') is True, 'expected a complete measured private pilot')
    check_counts(report, requested_trials=1, n=1, control_aborts=0)
    require(section(report, 'roles').get('stage_ranges') == ['0-1', '1-3', '3-4'], 'wrong stage coverage')
    tokens = report.get('tokens_per_trial')
    require(type(tokens) is int and tokens >= 8 and number(report, 'greedy_match_rate') == 1,
            'missing or mismatched greedy tokens')
    errors = []
    for name in ('control', 'hard_crash', 'silent_outage', 'corruption'):
        arm = section(report, name)
        check_counts(arm, n=1)
        require(arm.get('exact_match') is True, f'{name} differs from reference')
        errors.append(logit_error(arm))
        if name != 'control':
            check_recovery(arm)
    require(logit_error(report) == max(errors), 'inconsistent maximum logit error')


def private_tor():
    metadata = subprocess.check_output(['cargo', 'metadata', '--locked', '--no-deps', '--format-version=1'])
    if not has_node(json.loads(metadata)):
        require(not os.path.lexists('crates/pu-node/Cargo.toml'), 'pu-node is not in the workspace')
        message = 'NOT AVAILABLE: pu-node absent; no private C-Tor pilot ran.'
    else:
        require(os.environ.get('PU_NODE_LIVE_TOR') == '1', 'live private Tor is mandatory')
        subprocess.run(['tor', '--version'], check=True)
        output = cargo_test('-p', 'pu-node', '--test', 'pilot', LIVE_TEST, '--', '--exact')
        check_target(output, LIVE_TEST)
        # The integration test deletes its private report. Run the supported
        # CLI separately; only its new output can satisfy the evidence gate.
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            report = directory / 'pilot.json'
            start = directory.stat().st_mtime_ns
            subprocess.run(['cargo', 'run', '--locked', '-p', 'pu-node', '--bin', 'pu-node', '--',
                            'pilot', '--live-tor', '--work-dir', str(directory / 'run'),
                            '--out-report', str(report), '--trials', '1'], check=True, capture_output=True)
            check_pilot(report, start)
        message = 'PASS: single-host private C-Tor pilot; not two-host or public network evidence.'
    print(message)
    if 'GITHUB_STEP_SUMMARY' in os.environ:
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as summary:
            print(message, file=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=['rust', 'private-tor', *SUITES, 'full'])
    suite = parser.parse_args().suite
    if suite == 'rust':
        rust()
    elif suite == 'private-tor':
        private_tor()
    else:
        run_pytest(suite)
