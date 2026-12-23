"""Exercise the required checks with the same stdlib-only runner as check.py."""

import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ci import integration as checks

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / '.github/workflows/check.yml'
SETUP = ['bash ci/rust.sh', 'bash ci/linux.sh']
JOBS = {
    'check': ('ubuntu-24.04', 5, ['python3 check.py']),
    'supervisor-macos': ('macos-15', 15, [
        'bash ci/rust.sh', 'cargo test -p pu-supervisor --test unsupported --locked']),
    'linux-integration': ('ubuntu-24.04', 60, SETUP + [
        'cargo build --workspace --locked', 'cargo clippy --workspace --locked -- -D warnings',
        'python3 ci/integration.py rust', 'python3 ci/integration.py root',
        'python3 ci/integration.py worker', 'python3 ci/integration.py diloco',
        'python3 ci/integration.py full', 'cmp ci/Cargo.lock Cargo.lock']),
    'private-tor': ('ubuntu-24.04', 60, SETUP + [
        'PU_NODE_LIVE_TOR=1 python3 ci/integration.py private-tor']),
}


class WorkflowTests(unittest.TestCase):
    def check_jobs(self, workflow):
        # Accept only the simple, unconditional step form used here. Check the
        # job containing each command, not comments or strings elsewhere.
        header, jobs = workflow.split('\njobs:\n')
        # No extra defaults (e.g. a no-op shell), triggers, permissions or
        # environment overrides that could filter tests or redirect commands.
        directives = [line for line in header.splitlines() if line and not line.lstrip().startswith('#')]
        self.assertEqual(directives, [
            'name: Checks', 'on:', '  pull_request:', '  push:', '    branches: [main]',
            '  workflow_dispatch:', 'permissions:', '  contents: read', 'env:',
            "  RUSTUP_TOOLCHAIN: '1.100.1'", "  RUST_TEST_THREADS: '1'", "  HF_HUB_OFFLINE: '1'",
            "  OMP_NUM_THREADS: '1'", "  OPENBLAS_NUM_THREADS: '1'", 'concurrency:',
            '  group: ${{ github.workflow }}-${{ github.event.pull_request.number || github.ref }}',
            "  cancel-in-progress: ${{ github.event_name == 'pull_request' }}",
        ])
        self.assertNotRegex(workflow, r'pull_request_target|secrets\.|continue-on-error|\|\| true|: write')
        chunks = re.split(r'^  ([\w-]+):\n', jobs, flags=re.M)
        self.assertEqual(chunks[0], '')
        self.assertCountEqual(chunks[1::2], JOBS)
        for key, body in zip(chunks[1::2], chunks[2::2]):
            runner, minimum, commands = JOBS[key]
            config, steps = body.rstrip().split('\n    steps:\n')
            name, platform, timeout = config.splitlines()
            self.assertRegex(name, r'^    name: [\w (),-]+$')
            self.assertEqual(platform, '    runs-on: ' + runner)
            self.assertRegex(timeout, r'^    timeout-minutes: [0-9]+$')
            self.assertGreaterEqual(int(timeout.split()[-1]), minimum)
            checkout, *runs = steps.removeprefix('      - ').split('\n      - ')
            self.assertRegex(checkout, r'^uses: actions/checkout@[0-9a-f]{40} # v[\d.]+\n'
                                       r'        with:\n          persist-credentials: false$')
            actual = [re.sub(r'^name: [^\n]+\n        ', '', run) for run in runs]
            self.assertEqual(actual, ['run: ' + cmd for cmd in commands])

    def test_required_native_linux_jobs(self):
        self.check_jobs(WORKFLOW.read_text())

    def test_workflow_rejects_bypass(self):
        source = WORKFLOW.read_text()
        for old, new in [('contents: read', 'contents: write'), ('false\n', 'true\n'),
                         ('90\n', '5\n'), ('PU_NODE_LIVE_TOR=1', 'PU_NODE_LIVE_TOR=0'),
                         ('jobs:\n', 'defaults:\n  run:\n    shell: echo {0}\n\njobs:\n'),
                         ('env:\n', 'env:\n  PYTEST_ADDOPTS: -k test_llama_70b_gqa_full_context\n'),
                         ('run: python3 ci/integration.py worker', 'run: echo worker'),
                         ('run: cargo clippy', 'if: false\n        run: cargo clippy'),
                         ('--workspace --locked', '--workspace --locked || true')]:
            with self.subTest(new=new), self.assertRaises((AssertionError, ValueError)):
                self.check_jobs(source.replace(old, new, 1))

    def test_setup_and_pins(self):
        for name in ('linux.sh', 'rust.sh'):
            script = ROOT / 'ci' / name
            self.assertIn('set -euo pipefail', script.read_text().splitlines())
        packages = (ROOT / 'ci/requirements.txt').read_text().splitlines()
        for line in packages:
            self.assertRegex(line, r'^[\w.-]+==[\w.+-]+$')
        pins = dict(line.split('==') for line in packages)
        self.assertTrue({'pytest', 'torch', 'transformers', 'numpy', 'tokenizers', 'safetensors', 'blake3'} <= pins.keys())
        self.assertIn('torch==' + pins['torch'], (ROOT / 'ci/linux.sh').read_text())


PASSED = 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1s\n'
OFFLINE = 'test tests::live_c_tor_cookie_status_add_and_del_onion ... ok\n' + PASSED
LIVE = 'test live_tor_public_pilot ... ok\n' + PASSED


def pilot_sample():
    # A projection for parser tests only. Never use it to satisfy the job.
    return json.loads((ROOT / 'ci/fixtures/pilot.json').read_text())['report']


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'evidence'

    def test_pytest_must_execute_required_cases(self):
        for xml in ('', '<testcase name="other"/>', '<testcase name="wanted"><skipped/></testcase>',
                    '<testcase name="wanted"/><testcase name="other"><failure/></testcase>'):
            self.path.write_text(f'<testsuite>{xml}</testsuite>')
            with self.assertRaises(ValueError):
                checks.check_pytest(self.path, {'wanted'})
        self.path.write_text('<testsuite><testcase name="wanted"/></testsuite>')
        checks.check_pytest(self.path, {'wanted'})

    def test_only_explicit_cuda_skips_on_cpu_are_not_failures(self):
        skip = ('<testcase classname="python.pu_worker.tests.test_gpu_and_dtype" '
                'name="test_cuda_real_allocator_and_kv_release"><skipped type="pytest.skip" '
                'message="requires an NVIDIA CUDA device"/></testcase>')
        passed = '<testcase name="cpu"/>'
        for xml, cuda in [(skip, False), (passed + skip, True),
                          (passed + skip.replace('pytest.skip', 'pytest.xfail'), False),
                          (passed + skip.replace('NVIDIA CUDA device', 'import'), False),
                          (passed + skip.replace('test_gpu_and_dtype', 'test_split'), False),
                          (passed + skip.replace('test_cuda_real_allocator_and_kv_release', 'cpu'), False)]:
            self.path.write_text(f'<testsuite>{xml}</testsuite>')
            with self.subTest(xml=xml, cuda=cuda), self.assertRaises(ValueError):
                checks.check_pytest(self.path, {'cpu'}, cuda_available=cuda)
        self.path.write_text(f'<testsuite>{passed}{skip}</testsuite>')
        with contextlib.redirect_stdout(io.StringIO()) as output:
            checks.check_pytest(self.path, {'cpu'}, cuda_available=False)
        self.assertIn('NOT TESTED', output.getvalue())
        with self.assertRaises(ValueError):
            checks.check_pytest(self.path, {'test_cuda_real_allocator_and_kv_release'}, cuda_available=False)

    def test_pytest_selection_and_failure_propagation(self):
        expected = {'root': ['tests'], 'worker': ['python/pu_worker/tests'],
                    'diloco': ['python/pu_diloco/tests'], 'full': []}
        for suite, paths in expected.items():
            with self.subTest(suite=suite), patch.object(checks.subprocess, 'run') as run:
                run.side_effect = subprocess.CalledProcessError(5, 'pytest')
                with self.assertRaises(subprocess.CalledProcessError):
                    checks.run_pytest(suite)
                command = run.call_args.args[0]
                self.assertEqual(command[1:4], ['-m', 'pytest', '-ra'])
                self.assertTrue(command[4].startswith('--junitxml='))
                self.assertEqual(command[5:], paths)
                self.assertTrue(run.call_args.kwargs['check'])

    def test_linux_requires_workspace_and_exact_regression(self):
        with patch.object(checks.subprocess, 'run') as run, patch.object(checks, 'cargo_test') as cargo:
            cargo.side_effect = [OFFLINE, PASSED]
            checks.rust()
            run.assert_called_once_with(['tor', '--version'], check=True)
            self.assertEqual([call.args for call in cargo.call_args_list], [
                ('--workspace',), ('-p', 'pu-sandbox', '--test', 'redteam_issue_22',
                                    'rt_filesystem_landlock_world_writable_shard', '--', '--exact')])
            for output in ([PASSED], [OFFLINE, 'running 0 tests']):
                cargo.side_effect = output
                with self.assertRaises(ValueError):
                    checks.rust()

    def test_workspace_rejects_bad_target_between_passing_targets(self):
        for bad in (PASSED.replace('0 failed', '1 failed'),
                    PASSED.replace('0 ignored', '2 ignored'),
                    PASSED.replace('1 passed', '-1 passed'),
                    'test result: ok. 1 passed;\n'):
            with self.subTest(summary=bad), patch.object(checks.subprocess, 'run'), \
                 patch.object(checks, 'cargo_test', side_effect=[OFFLINE + bad + PASSED, PASSED]) as cargo:
                with self.assertRaises(ValueError):
                    checks.rust()
                cargo.assert_called_once_with('--workspace')

    def test_no_success_from_zero_ignored_or_unrelated_output(self):
        checks.check_target(PASSED)
        for text in ('', 'running 1 test', 'running 0 tests', PASSED * 2,
                     PASSED.replace('1 passed', '0 passed'), PASSED.replace('0 ignored', '1 ignored')):
            with self.subTest(text=text), self.assertRaises(ValueError):
                checks.check_target(text)

    def test_zero_trial_fixture_never_counts_as_recovery(self):
        with self.assertRaises(ValueError):
            checks.check_pilot(ROOT / 'ci/fixtures/pilot.json', 0)
        self.path.write_text(json.dumps({
            'evidence_tag': 'FIXTURE', 'complete': False, 'n': 0, 'separate_client_tor': False,
            'control_aborts': 1, 'transport': 'private-c-tor', 'stage_ranges': [[0, 1], [1, 3], [3, 4]],
            'tokens': [1], 'reference_tokens': [1], 'max_abs_logit_error': 0, 'recovered': True,
        }))
        with self.assertRaises(ValueError):
            checks.check_pilot(self.path, 0)

    def test_pilot_rejects_missing_stale_linked_or_ambiguous_evidence(self):
        with self.assertRaises(FileNotFoundError):
            checks.check_pilot(self.path, 0)
        self.path.write_text(json.dumps(pilot_sample()))
        checks.check_pilot(self.path, 0)
        with self.assertRaises(ValueError):
            checks.check_pilot(self.path, self.path.stat().st_mtime_ns + 1)
        link = self.path.with_name('link')
        link.symlink_to(self.path)
        with self.assertRaises(ValueError):
            checks.check_pilot(link, 0)
        link.unlink()
        os.link(self.path, link)
        with self.assertRaises(ValueError):
            checks.check_pilot(self.path, 0)
        link.unlink()
        self.path.write_text('{"complete":false,' + json.dumps(pilot_sample())[1:])
        with self.assertRaises(ValueError):
            checks.check_pilot(self.path, 0)

    def reject_mutations(self, fields):
        for field, values in fields.items():
            for value in [None, *values]:
                with self.subTest(field=field, value=value):
                    report = pilot_sample()
                    *parents, key = field.split('.')
                    obj = report
                    for parent in parents:
                        obj = obj[parent]
                    if value is None:
                        del obj[key]
                    else:
                        obj[key] = value
                    self.path.write_text(json.dumps(report))
                    with self.assertRaises(ValueError):
                        checks.check_pilot(self.path, 0)

    def test_invalid_pilot_metrics(self):
        self.reject_mutations({
            'roles.stage_ranges': [[], ['1-3', '0-1', '3-4'], ['0-1', '2-3', '3-4']],
            'evidence_tag': ['FIXTURE'], 'transport': ['loopback', 'public'],
            'complete': [False, 1], 'separate_client_tor': [False, 'true'],
            'n': [0, True, 2], 'requested_trials': [0, 2, 1.0], 'control_aborts': [1, False],
            'tokens_per_trial': [0, 1, True], 'greedy_match_rate': [0, 0.99999, True, '1'],
        })
        for prefix in ('', 'control.', 'hard_crash.', 'silent_outage.', 'corruption.'):
            self.reject_mutations({prefix + 'max_logit_linf': [
                -1, False, '0', 0.00010001, float('inf'), float('nan')]})
        report = pilot_sample()
        report['max_logit_linf'] = report['control']['max_logit_linf'] = 1e-4
        self.path.write_text(json.dumps(report))
        checks.check_pilot(self.path, 0)
        report['max_logit_linf'] = 0
        self.path.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            checks.check_pilot(self.path, 0)

    def test_every_arm_requires_complete_reference_and_recovery_evidence(self):
        for arm in ('control', 'hard_crash', 'silent_outage', 'corruption'):
            self.reject_mutations({arm: [False, {}], f'{arm}.n': [0, 2, True],
                                   f'{arm}.exact_match': [False, 1]})
            if arm != 'control':
                for key, bad in {
                    'matches_control': [False, 1], 'leaked_workers': [1], 'workers_checked': [0, 11],
                    'lost_tokens': [1], 'duplicated_tokens': [1], 'loss_trials': [1, False],
                    'replay': [{}], 'replay.n': [0, 2], 'replay.committed_rows': [0, 5],
                    'replay.exact_layer_outputs': [0, 23], 'replay.comparison': ['position_only'],
                    'detection_delay_ms': [{}], 'recovery_ms': [{}], 'recovery_ms.n': [0],
                    'recovery_ms.p50': [0, False, float('inf')], 'recovery_ms.p95': [-1],
                }.items():
                    self.reject_mutations({f'{arm}.{key}': bad})

    def test_package_drives_live_gate(self):
        def run(cmd, **kwargs):
            if cmd[0] == 'tor':
                return subprocess.CompletedProcess(cmd, 0)
            self.assertEqual(kwargs.get('env', os.environ)['PU_NODE_LIVE_TOR'], '1')
            if cmd[1] == 'test':
                self.assertEqual(cmd, ['cargo', 'test', '--locked', '-p', 'pu-node', '--test',
                                       'pilot', 'live_tor_public_pilot', '--', '--exact'])
                return subprocess.CompletedProcess(cmd, status, stdout)
            self.assertEqual(cmd[:10], ['cargo', 'run', '--locked', '-p', 'pu-node', '--bin',
                                        'pu-node', '--', 'pilot', '--live-tor'])
            work, report = Path(cmd[11]), Path(cmd[13])
            self.assertEqual(cmd[10:], ['--work-dir', str(work), '--out-report', str(report), '--trials', '1'])
            self.assertEqual(work.parent, report.parent)
            self.assertEqual(report.parent.stat().st_mode & 0o777, 0o700)
            self.assertFalse(report.exists())
            self.assertTrue(kwargs['check'])
            if cli_failure:
                raise subprocess.CalledProcessError(1, cmd)
            if incomplete:
                report.write_text(json.dumps(pilot_sample() | {'complete': False, 'n': 0}))
            return subprocess.CompletedProcess(cmd, 0)

        package = {'id': 'local', 'name': 'pu-net'}
        metadata = {'packages': [package], 'workspace_members': ['local']}
        with patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(self.path), PU_NODE_LIVE_TOR='0'), \
             patch.object(checks.subprocess, 'check_output', side_effect=lambda _: json.dumps(metadata)), \
             patch.object(checks.subprocess, 'run', side_effect=run) as runner, \
             patch('os.path.lexists', return_value=True) as manifest, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                checks.private_tor()  # manifest present but omitted from the workspace
            manifest.return_value = False
            checks.private_tor()
            self.assertIn('NOT AVAILABLE', self.path.read_text())
            package['name'] = 'pu-node'
            with self.assertRaises(ValueError):
                checks.private_tor()
            runner.assert_not_called()
            os.environ['PU_NODE_LIVE_TOR'] = '1'
            status, stdout, cli_failure, incomplete = 0, LIVE, False, False
            with self.assertRaises(FileNotFoundError):
                checks.private_tor()
            incomplete = True
            with self.assertRaises(ValueError):
                checks.private_tor()
            cli_failure = True
            with self.assertRaises(subprocess.CalledProcessError):
                checks.private_tor()
            for stdout in ('running 0 tests', 'test unrelated ... ok\n' + PASSED, PASSED,
                           LIVE.replace('1 passed', '2 passed')):
                with self.subTest(output=stdout), self.assertRaises(ValueError):
                    checks.private_tor()
            stdout, status = LIVE, 101
            with self.assertRaises(subprocess.CalledProcessError):
                checks.private_tor()
            self.assertNotIn('PASS', self.path.read_text())
