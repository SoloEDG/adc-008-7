"""Acceptance tests for variable-length causal context inference.

Covers the four semantic obligations from the task:
  1. per-position causality (a position is affected only by earlier positions);
  2. request/session isolation when short and long sequences interleave;
  3. whole-arrival vs segmented-arrival parity under identical legal context;
  4. deterministic, repeatable results or explicit rejections for empty context
     and truncation; plus the joint result-drift / p95 / working-set gates.

The service binary is overridable via SEQ_SERVICE so the same suite runs against
the Metal implementation on macOS. Defaults to the portable CPU build.
"""
import json
import math
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICE = Path(os.environ.get('SEQ_SERVICE', ROOT / 'native/build/service-portable'))
K, H = 64, 32
P95_LIMIT_MS = 50.0
PEAK_RSS_LIMIT_BYTES = 256 * 1024 * 1024
SCALED_ERROR_LIMIT = 1e-4


def run(args, records=''):
    result = subprocess.run([str(SERVICE), *args], input=records, capture_output=True, text=True)
    return result, [json.loads(line) for line in result.stdout.splitlines()]


def seq_rows(value_fn, length):
    return [[value_fn(t, k) for k in range(K)] for t in range(length)]


def replay_rows(seq_id, length):
    def value(t, k):
        h = (seq_id * 73856093) ^ ((t + 1) * 19349663) ^ ((k + 3) * 83492791)
        return ((h % 201) - 100) / 100.0
    return seq_rows(value, length)


def records_to_text(records):
    return ''.join(json.dumps(r) + '\n' for r in records)


class CausalServiceTests(unittest.TestCase):
    def assertOk(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_whole_and_segmented_arrival_are_bit_identical(self):
        rows = replay_rows(1, 11)
        whole = [{'id': 'whole', 'sequence': rows, 'contextLimit': 128}]
        segmented = [
            {'id': f'seg{i}', 'sessionId': 'sess', 'contextLimit': 128,
             'sequence': rows[start:start + add]}
            for i, (start, add) in enumerate([(0, 2), (2, 3), (5, 1), (6, 5)])
        ]
        _, out_w = run(['--mode', 'stdin', '--batch', '4', '--verify'], records_to_text(whole))
        _, out_s = run(['--mode', 'stdin', '--batch', '4', '--verify'], records_to_text(segmented))
        whole_res = next(r for r in out_w if r['type'] == 'sequence_result')
        last_seg = [r for r in out_s if r['type'] == 'sequence_result'][-1]
        self.assertEqual(whole_res['positions'], 11)
        self.assertEqual(last_seg['positions'], 11)
        self.assertEqual(whole_res['output'], last_seg['output'])  # exact, no tolerance
        # Every segmented response is a full visible window, growing monotonically.
        sizes = [r['positions'] for r in out_s if r['type'] == 'sequence_result']
        self.assertEqual(sizes, [2, 5, 6, 11])

    def test_causality_later_positions_never_affect_earlier_ones(self):
        base = replay_rows(7, 8)
        changed = [row[:] for row in base]
        for k in range(K):
            changed[7][k] += 0.5
        rec_a = [{'id': 'a', 'sequence': base}]
        rec_b = [{'id': 'b', 'sequence': changed}]
        _, out_a = run(['--mode', 'stdin'], records_to_text(rec_a))
        _, out_b = run(['--mode', 'stdin'], records_to_text(rec_b))
        ya = next(r for r in out_a if r['type'] == 'sequence_result')['output']
        yb = next(r for r in out_b if r['type'] == 'sequence_result')['output']
        for t in range(7):
            self.assertEqual(ya[t * H:(t + 1) * H], yb[t * H:(t + 1) * H], f'position {t} leaked future')
        self.assertNotEqual(ya[7 * H:], yb[7 * H:])

    def test_interleaved_sessions_are_strictly_isolated(self):
        # Two sessions and standalone requests interleave; each session must equal its
        # own whole-arrival run regardless of what the other sessions do in between.
        rows_a, rows_b = replay_rows(3, 9), replay_rows(9, 7)
        _, whole_a = run(['--mode', 'stdin'], records_to_text([{'id': 'wa', 'sequence': rows_a}]))
        _, whole_b = run(['--mode', 'stdin'], records_to_text([{'id': 'wb', 'sequence': rows_b}]))
        want_a = next(r for r in whole_a if r['type'] == 'sequence_result')['output']
        want_b = next(r for r in whole_b if r['type'] == 'sequence_result')['output']
        interleave = [
            {'id': 'a0', 'sessionId': 'A', 'sequence': rows_a[0:2]},
            {'id': 'b0', 'sessionId': 'B', 'sequence': rows_b[0:3]},
            {'id': 'solo', 'sequence': replay_rows(5, 2)},
            {'id': 'a1', 'sessionId': 'A', 'sequence': rows_a[2:6]},
            {'id': 'b1', 'sessionId': 'B', 'sequence': rows_b[3:7]},
            {'id': 'a2', 'sessionId': 'A', 'sequence': rows_a[6:9]},
            {'id': 'solo2', 'sequence': replay_rows(6, 1)},
        ]
        _, out = run(['--mode', 'stdin', '--batch', '2'], records_to_text(interleave))
        seq = {r['id']: r for r in out if r['type'] == 'sequence_result'}
        self.assertEqual(seq['a2']['output'], want_a)
        self.assertEqual(seq['b1']['output'], want_b)
        # Solo one-shot requests never created or mutated a session.
        self.assertTrue(seq['solo']['oneShot'] and seq['solo2']['oneShot'])
        self.assertEqual(seq['a2']['contextWindow'], 9)
        self.assertEqual(seq['b1']['contextWindow'], 7)

    def test_empty_context_is_deterministically_rejected(self):
        records = [
            {'id': 'e1', 'sequence': []},
            {'id': 'e2', 'sessionId': 's', 'sequence': []},
            {'id': 'e3', 'sequence': [[]]},
        ]
        result, out = run(['--mode', 'stdin'], records_to_text(records))
        self.assertOk(result)
        rejects = {(r['id'], r['reason']) for r in out if r['type'] == 'reject'}
        self.assertIn(('e1', 'empty_sequence'), rejects)
        self.assertIn(('e2', 'empty_sequence'), rejects)
        # Repeating the same empty request yields the same reason again.
        result2, out2 = run(['--mode', 'stdin'], records_to_text([records[0]]))
        self.assertOk(result2)
        self.assertEqual([r for r in out2 if r['type'] == 'reject'][0]['reason'], 'empty_sequence')

    def test_bad_width_and_nonfinite_and_limit_are_rejected(self):
        records = [
            {'id': 'width', 'sequence': [[0.0] * (K - 1)]},
            {'id': 'nan', 'sequence': [[float('nan')] * K]},
            {'id': 'inf', 'sequence': [[float('inf')] * K]},
            {'id': 'limit0', 'sequence': replay_rows(2, 1), 'contextLimit': 0},
            {'id': 'limitbig', 'sequence': replay_rows(2, 1), 'contextLimit': 1025},
        ]
        result, out = run(['--mode', 'stdin'], records_to_text(records))
        self.assertOk(result)
        reasons = {r['id']: r['reason'] for r in out if r['type'] == 'reject'}
        self.assertEqual(reasons['width'], 'invalid_sequence_width')
        self.assertEqual(reasons['nan'], 'nonfinite_value')
        self.assertEqual(reasons['inf'], 'nonfinite_value')
        self.assertEqual(reasons['limit0'], 'invalid_context_limit')
        self.assertEqual(reasons['limitbig'], 'invalid_context_limit')

    def test_over_limit_hard_rejects_but_explicit_truncation_is_repeatable(self):
        rows = replay_rows(4, 10)
        hard = [{'id': 'hard', 'sequence': rows, 'contextLimit': 4}]
        trunc_one = [{'id': 'trunc', 'sequence': rows, 'contextLimit': 4, 'truncate': True}]
        _, out_hard = run(['--mode', 'stdin'], records_to_text(hard))
        self.assertEqual(
            next(r for r in out_hard if r['type'] == 'reject')['reason'], 'context_limit_exceeded')
        # Truncation: drops the first 6 positions, restarts retained window at zero state.
        result, out_t1 = run(['--mode', 'stdin', '--verify'], records_to_text(trunc_one))
        self.assertOk(result)
        r1 = next(r for r in out_t1 if r['type'] == 'sequence_result')
        self.assertTrue(r1['truncated'])
        self.assertEqual(r1['droppedPositions'], 6)
        self.assertEqual(r1['contextStart'], 6)
        self.assertEqual(r1['positions'], 4)
        # Independent one-shot over exactly the retained window must match exactly.
        window_only = [{'id': 'win', 'sequence': rows[6:], 'contextLimit': 4}]
        _, out_win = run(['--mode', 'stdin'], records_to_text(window_only))
        rwin = next(r for r in out_win if r['type'] == 'sequence_result')
        self.assertEqual(r1['output'], rwin['output'])
        # Repeatability: same request twice gives identical bytes.
        _, out_t2 = run(['--mode', 'stdin'], records_to_text(trunc_one))
        r2 = next(r for r in out_t2 if r['type'] == 'sequence_result')
        self.assertEqual(r1['output'], r2['output'])

    def test_segmented_truncation_matches_window_oneshot(self):
        rows = replay_rows(8, 12)
        segmented = [
            {'id': f't{i}', 'sessionId': 'ts', 'sequence': rows[s:s + 3],
             'contextLimit': 6, 'truncate': True}
            for i, s in enumerate(range(0, 12, 3))
        ]
        _, out = run(['--mode', 'stdin', '--verify'], records_to_text(segmented))
        last = [r for r in out if r['type'] == 'sequence_result'][-1]
        self.assertEqual(last['positions'], 6)
        self.assertEqual(last['droppedPositions'], 3)
        _, out_win = run(['--mode', 'stdin'],
                         records_to_text([{'id': 'w', 'sequence': rows[6:], 'contextLimit': 6}]))
        win = next(r for r in out_win if r['type'] == 'sequence_result')
        self.assertEqual(last['output'], win['output'])

    def test_context_limit_mismatch_and_duplicate_ids_rejected(self):
        records = [
            {'id': 'x1', 'sessionId': 's', 'sequence': replay_rows(1, 1), 'contextLimit': 8},
            {'id': 'x2', 'sessionId': 's', 'sequence': replay_rows(1, 1), 'contextLimit': 16},
            {'id': 'x1', 'sequence': replay_rows(1, 1)},
        ]
        result, out = run(['--mode', 'stdin'], records_to_text(records))
        self.assertOk(result)
        reasons = {r['id']: r['reason'] for r in out if r['type'] == 'reject'}
        self.assertEqual(reasons['x2'], 'context_limit_mismatch')
        self.assertEqual(reasons['x1'], 'duplicate_id')

    def test_legacy_vector_path_still_served_alongside_sequences(self):
        records = [
            {'id': 'v', 'vector': [0.25] * K},
            {'id': 'q', 'sequence': replay_rows(2, 2)},
        ]
        result, out = run(['--mode', 'stdin'], records_to_text(records))
        self.assertOk(result)
        kinds = {r['type'] for r in out if r['type'] in ('result', 'sequence_result')}
        self.assertEqual(kinds, {'result', 'sequence_result'})

    def test_causal_replay_enforces_joint_acceptance_gates(self):
        result, out = run(['--mode', 'replay', '--trace', 'causal', '--batch', '8',
                           '--summary-only', '--verify'])
        report = out[0]
        self.assertOk(result)
        self.assertEqual(report['failed'], 0)
        self.assertEqual(report['rejected'], 0)
        gates = report['acceptance']
        self.assertTrue(gates['allPassed'], gates)
        # Result differential: zero whole-vs-segmented drift, double reference within tolerance.
        self.assertEqual(report['segmentDriftMaxAbs'], 0.0)
        self.assertGreater(report['segmentDriftPositions'], 0)
        self.assertLessEqual(report['maxScaledError'], SCALED_ERROR_LIMIT)
        self.assertTrue(math.isfinite(report['maxScaledError']))
        # Per-request p95 latency gate.
        self.assertLessEqual(report['p95LatencyMs'], P95_LIMIT_MS)
        self.assertEqual(len(report['latencySamplesMs']), report['completed'])
        # Peak working set: logical bound is finite and far below the process RSS ceiling.
        self.assertGreater(report['logicalPeakWorkingSetBytes'], 0)
        self.assertLessEqual(report['processPeakRssBytes'], PEAK_RSS_LIMIT_BYTES)

    def test_working_set_is_bounded_by_context_limit(self):
        # A session at the largest context limit must not exceed the documented logical
        # per-session bound: limit input rows + the model parameters + scratch hidden state.
        limit = 128
        records = [{'id': 'big', 'sessionId': 'big', 'sequence': replay_rows(11, limit),
                    'contextLimit': limit, 'truncate': True}]
        result, out = run(['--mode', 'stdin', '--summary-only'], records_to_text(records))
        self.assertOk(result)
        report = next(r for r in out if r['type'] == 'report')
        model_bytes = (K * H + H * H + H) * 4
        # Report counts model bytes once, plus the session history and this batch's
        # input/output rows; the cap below is the session bound plus model plus batch.
        batch_bytes = limit * (K + H) * 4
        per_session_cap = limit * K * 4 + H * 4
        self.assertLessEqual(report['logicalPeakWorkingSetBytes'],
                             model_bytes + per_session_cap + batch_bytes)


if __name__ == '__main__':
    unittest.main(verbosity=2)
