"""Workload selection rules of qualify.py on synthetic rung records (no SDK, no Rocq)."""
import json
import unittest

import qualify

FAST = {'launch_wall_seconds_median': 3.0}


def ref(validated=True, proved=True, cycles=10000, spread=100, kernel=5000, ram=8000, proof=30.0):
    fast = {**FAST, 'launches': 5,
            'cycle_count': {'median': cycles, 'min': cycles - spread // 2, 'max': cycles + spread - spread // 2},
            'pe_cycles_max': {'median': kernel, 'min': kernel, 'max': kernel}}
    return {'status': 'qualified' if validated else 'simulation_failed', 'proved': proved,
            'validated': validated, 'cycles': cycles if validated else None,
            'samples': [cycles] * 5 if validated else None,
            'seconds': {'proof': proof, 'build': 20.0}, 'fast': fast,
            'profile': {'max_pe_ram_bytes': ram}}


def rung(shape, **refs):
    value = {'shape': list(shape), 'global_mkn': [2 * n for n in shape], 'references': refs}
    value['verdict'] = qualify.judge(value)
    return value


class Selection(unittest.TestCase):
    def test_small_tile_is_never_selected(self):
        rungs = [rung(qualify.SMALL, a=ref())]
        self.assertTrue(rungs[0]['verdict']['qualifies'])
        self.assertEqual(qualify.select(rungs)['kind'], 'none')

    def test_target_is_faster_compatible_reference_and_first_passing_rung_wins(self):
        rungs = [rung(qualify.SMALL, a=ref(kernel=200)),
                 rung((4, 4, 4), a=ref(cycles=9300, kernel=900), b=ref(cycles=9200, kernel=800)),
                 rung((8, 8, 8), a=ref(cycles=20000, kernel=9000), b=ref(cycles=21000, kernel=9500)),
                 rung((16, 16, 16), a=ref(cycles=90000, kernel=70000))]
        self.assertEqual(rungs[1]['verdict']['target'], 'b')
        self.assertFalse(rungs[1]['verdict']['qualifies'])  # kernel share 800/9200 < 0.25
        selected = qualify.select(rungs)
        self.assertEqual((selected['shape'], selected['kind'], selected['target']),
                         ([8, 8, 8], 'qualified', 'a'))
        self.assertTrue(qualify._stop_after(rungs[2]))

    def test_jitter_gate_uses_whole_job_sample_spread(self):
        noisy = rung((8, 8, 8), a=ref(cycles=20000, kernel=6000, spread=1000))
        self.assertFalse(noisy['verdict']['gates']['kernel_over_jitter']['pass'])
        exact = rung((8, 8, 8), a=ref(cycles=20000, kernel=6000, spread=0))
        self.assertEqual(exact['verdict']['gates']['kernel_over_jitter']['value'], 'inf')
        self.assertTrue(exact['verdict']['qualifies'])

    def test_single_launch_cannot_pass_the_jitter_gate(self):
        one = ref(cycles=20000, kernel=9000)
        one['fast'].update(launches=1, samples_match_entry=True,
                           cycle_count={'median': 20000, 'min': 20000, 'max': 20000})
        value = qualify.gates(one)['kernel_over_jitter']
        self.assertIsNone(value['value'])
        self.assertIsNone(value['pass'])
        inconsistent = ref(cycles=20000, kernel=9000)
        inconsistent['fast']['samples_match_entry'] = False
        self.assertIsNone(qualify.gates(inconsistent)['kernel_over_jitter']['pass'])

    def test_escalation_continues_when_another_compatible_reference_still_fits(self):
        slow_big = ref(cycles=20000, kernel=9000, ram=40000)
        other = ref(cycles=21000, kernel=9000, ram=8000)
        rung_ = rung((8, 8, 8), a=slow_big, b=other)
        self.assertFalse(rung_['verdict']['qualifies'])  # target a fails pe_ram
        self.assertFalse(qualify._stop_after(rung_))     # b still fits: keep looking

    def test_weak_signal_takes_largest_usable_rung(self):
        rungs = [rung((4, 4, 4), a=ref(kernel=900)), rung((8, 8, 8), a=ref(kernel=2000)),
                 rung((16, 16, 16), a=ref(ram=40000, kernel=9000))]
        self.assertEqual(qualify.select(rungs), {'shape': [8, 8, 8], 'kind': 'weak_signal', 'target': 'a'})

    def test_cost_and_memory_gates_stop_escalation(self):
        slow = rung((16, 16, 16), a=ref(kernel=50000, proof=qualify.CRITERIA['evaluation_seconds_max']))
        self.assertFalse(slow['verdict']['qualifies'])
        self.assertTrue(qualify._stop_after(slow))
        unknown = rung((16, 16, 16), a={**ref(kernel=50000), 'profile': {}})
        self.assertIsNone(unknown['verdict']['gates']['pe_ram']['pass'])
        self.assertFalse(unknown['verdict']['qualifies'])  # a missing counter never passes

    def test_mismatching_baselines_give_non_ranking_workload_without_target(self):
        rungs = [rung((4, 4, 4), a=ref(validated=False, kernel=900), b=ref(validated=False, kernel=800)),
                 rung((8, 8, 8), a=ref(validated=False, cycles=20000, kernel=9000),
                      b=ref(validated=False, cycles=19000, kernel=8000))]
        self.assertEqual(rungs[1]['verdict']['compatible'], [])
        self.assertEqual(rungs[1]['verdict']['measured_unqualified'], 'b')
        self.assertFalse(rungs[1]['verdict']['qualifies'])
        selected = qualify.select(rungs)
        self.assertEqual(selected, {'shape': [8, 8, 8], 'kind': 'non_ranking', 'target': None})
        frozen = qualify.frozen(rungs, selected, 5)
        self.assertFalse(frozen['speed_workload'])
        self.assertNotIn('baseline_cycles', frozen)

    def test_unproved_rung_stops_and_is_never_selected(self):
        rungs = [rung((4, 4, 4), a=ref(proved=False, validated=False) | {'fast': None})]
        self.assertTrue(qualify._stop_after(rungs[0]))
        self.assertEqual(qualify.select(rungs)['kind'], 'none')

    def test_summary_has_no_private_paths(self):
        home = str(qualify.Path.home())
        record = rung((8, 8, 8), a=ref(kernel=9000, cycles=20000))
        result = {'criteria': qualify.CRITERIA, 'ladder': [], 'rungs': [record],
                  'selection': qualify.select([record]), 'deep': qualify._compact(
                      {'run_dir': home, 'note': f'see {home}/log', 'artifacts': {'a': home}})}
        summary = qualify.summary(result, ['qualify.py'])
        text = json.dumps(summary)
        self.assertNotIn(home, text)
        self.assertNotIn(str(qualify.ROOT), text)
        self.assertNotIn('numeric_policy', summary['criteria'])
        self.assertNotIn('oracle', summary['criteria']['compatible'])


if __name__ == '__main__':
    unittest.main()
