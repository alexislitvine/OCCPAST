from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest

from histocc.scheme_names import name_rows
from histocc.samplers import JointSamplerConfig, JointStratifiedBatchSampler, SamplerRecordMeta
from pst2_titles import dump, load, review, screen, validate, compact, digest


class Names(unittest.TestCase):
    def test_experiment_c(self):
        codes = [("a","b")]*180 + [("c",)]*20 + [("d",)]*2 + [("e",)]*3
        records = [SamplerRecordMeta(i,"en",str(i),len(row),
                   source_dataset=("core" if i<200 else "pst2_scheme_name" if i<202 else "pst2_rare_c"))
                   for i,row in enumerate(codes)]
        data = NS(store=NS(canonical_code_sets=codes),records=records)
        def make(enabled):
            return JointStratifiedBatchSampler(data,config=JointSamplerConfig.for_pst2_v2(
                batch_size=10,coverage_round=True,scheme_names=True,frequency_weighting=True,
                rare_titles=enabled), rank=0,num_replicas=1)
        with self.assertRaisesRegex(ValueError,"Unexpected experiment C"):
            make(False)
        sampler=make(True)
        self.assertEqual(len(sampler.coverage_weights),200)
        seen=set()
        for epoch in range(3):
            plan=sampler.build_global_plan(epoch)
            self.assertEqual(plan.audit_report.total_multi_code_draws,180)
            self.assertEqual(plan.audit_report.source_dataset_counts["pst2_rare_c"],1)
            self.assertEqual(plan.audit_report.source_dataset_counts["pst2_scheme_name"],1)
            seen.update(i for i in plan.global_indices if i>=202)
        self.assertEqual(seen,{202,203,204})

    def test_scheme(self):
        records=[NS(index=i,machine_code=str(i),name=n)
                 for i,n in enumerate(["Dry Waller","dealer","DEALER","a, b"])]
        known={("en","a, b"):{"1"},("fr","a, b"):{"3"}}
        checks={(r.index,l):reason for r,l,reason in name_rows(
            NS(records=records),known,{("en","dry waller")},{str(i):i for i in range(4)})}
        self.assertEqual(checks[0,"en"],"added")
        self.assertEqual(checks[1,"en"],"ambiguous_name")
        self.assertEqual(checks[3,"en"],"label_conflict")
        self.assertEqual(checks[3,"fr"],"already_present")

    def test_name_draws(self):
        codes=[("a","b")]*180+[("c",)]*20+[("d",)]*10
        data=NS(store=NS(canonical_code_sets=codes),records=[
            SamplerRecordMeta(i,"en",str(i),len(row),
                              source_dataset="pst2_scheme_name" if i>=200 else "core")
            for i,row in enumerate(codes)])
        sampler=JointStratifiedBatchSampler(data,config=JointSamplerConfig.for_pst2_v2(
            batch_size=10,coverage_round=True,scheme_names=True,frequency_weighting=True),
            rank=0,num_replicas=1)
        plan=sampler.build_global_plan()
        self.assertEqual(len(plan.global_indices),200)
        self.assertEqual(sum(i>=200 for i in plan.global_indices),1)
        self.assertEqual(plan.audit_report.total_multi_code_draws,180)
        self.assertEqual(len(sampler.coverage_weights),200)
        self.assertEqual(len({i for e in range(10) for i in sampler.build_global_plan(e).global_indices
                              if i>=200}),10)

    def test_blind(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            p=dict(id="task",uuid="test",answer="A",options={"A":{"name":"trade of lead"}},
                   examples=[dict(source_id="s",text="lead dealers",family="fam")])
            c=dict(text="dealers in lead",source_id="s",rationale="same material")
            self.assertEqual(validate(c,p,{digest(compact(c["text"]))}),"collision")
            self.assertEqual(validate(dict(c,text="dealers, lead"),p,set()),"punctuation")
            self.assertEqual(validate(dict(c,text="dealers in metal"),p,set()),"unsupported_words")
            dump(folder/"evidence.private.jsonl",[p])
            dump(folder/"blocked.private.jsonl",[])
            dump(folder/"gen",[dict(id="task",model="generator",candidates=[c])])
            screen(folder,folder/"gen")
            q=next(load(folder/"verify.jsonl"))
            self.assertNotIn("answer",str(q))
            dump(folder/"reply",[dict(id=q["id"],model="verifier",choice="A",rationale="yes")])
            review(folder,folder/"reply")
            result=next(load(folder/"human_review.jsonl"))
            self.assertEqual(result["approval_state"],"pending")
            self.assertEqual(result["source_family"],"fam")
