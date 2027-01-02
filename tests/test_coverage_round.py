import unittest
from collections import Counter
from types import SimpleNamespace

from histocc.quota_schedule import Curriculum
from histocc.samplers import (
    JointSamplerConfig, JointStratifiedBatchSampler, SamplerRecordMeta, coverage_weight,
)


class TestCoverageRound(unittest.TestCase):
    def test_worker_draw_positions_and_resume(self):
        codes = [('a','b')]*90+[('a',)]*10
        ds = SimpleNamespace(store=SimpleNamespace(canonical_code_sets=codes),
            records=[SamplerRecordMeta(i, 'en', str(i), len(row)) for i, row in enumerate(codes)])
        cfg = JointSamplerConfig.for_pst2_v2(batch_size=10, coverage_round=True, yield_batches=True,
                                             frequency_weighting=True, auto_advance_epoch=False)
        sampler = JointStratifiedBatchSampler(ds, config=cfg, num_replicas=2, rank=1)
        sampler.set_epoch(5)
        batches = list(sampler)
        self.assertEqual([pos for b in batches for _,epoch,pos in b if epoch==5], list(range(1,100,2)))
        sampler.set_cursor(2)
        self.assertEqual(list(sampler), batches[2:])
        sampler.set_epoch(6)
        self.assertEqual(next(iter(sampler))[0][1],6)

    def test_relative_weights(self):
        self.assertEqual([coverage_weight(n) for n in [1, 9, 10, 49, 50, 99, 100, 499, 500]],
                         [4, 4, 3, 3, 2, 2, 1.5, 1.5, 1])
        with self.assertRaises(ValueError):
            coverage_weight(0)

    def test_plan_and_control(self):
        codes = [(str(i) if i < 40 else 'common',) for i in range(600)]
        codes.extend([('a', 'b')] * 600)
        ds = SimpleNamespace(store=SimpleNamespace(canonical_code_sets=codes),
            records=[SamplerRecordMeta(i, ('en','fr')[i%2], str(i), len(row))
                     for i, row in enumerate(codes)])
        def plan(weighted, stage, rank=0):
            cfg = JointSamplerConfig.for_pst2_v2(batch_size=10, coverage_round=True,
                frequency_weighting=weighted, seed=42)
            sampler = JointStratifiedBatchSampler(ds, config=cfg, num_replicas=3, rank=rank)
            sampler.set_quota_stage(stage)
            return sampler.build_global_plan()
        for stage, minimum in enumerate((9, 5, 3)):
            a, b = plan(True, stage), plan(False, stage)
            self.assertEqual(a.global_indices, plan(True, stage, 1).global_indices)
            self.assertTrue(all(sum(i >= 600 for i in batch)==minimum for batch in a.rank_batches))
            def strata(p):
                return Counter((i%2, len(codes[i])) for i in p.global_indices)
            self.assertEqual(strata(a), strata(b))
            self.assertGreater(a.audit_report.frequency_draws['4.0'], b.audit_report.frequency_draws['4.0'])

    def test_stage_floor_and_restore(self):
        settings = dict(coverage_round=True, initial_min_f1=.82, later_min_f1=.855)
        c = Curriculum(settings)
        g = dict(f1=.86, recall=.87, double_recall=.86, code_recall=.60, pair_exact=.52,
                 multi_exact=.50, false_multiple=.03)
        for step in range(2000, 12001, 2000):
            c.observe(step, dict(overall=dict(gate=g), by_lang={}))
            if step%6000==0:
                self.assertEqual(c.pending,'reduce')
                c.advance(step)
        self.assertEqual(Curriculum.restore(settings,c.state()).quota,.30)
        self.assertEqual(Curriculum({},stage=2).quota,.20)
        with self.assertRaises(ValueError):
            Curriculum.restore({},c.state())
