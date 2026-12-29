"""Comprehensive Package E & Training Integration Tests (pure-Python + optional PyTorch).

Run in standard sandbox with:
    /usr/bin/python3 -m unittest tests/test_training_engine_e.py -v
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import types
import unittest
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


def _load_loss_modules():
    """Import order_invariant.py and mixer.py cleanly even when torch is absent.

    NOTE: ``histocc/loss/__init__.py`` eagerly imports ``sequence_loss.py`` which
    depends on ``torch``. When ``torch`` is installed we import normally; when
    absent we load the pure-Python-guarded modules directly via importlib without
    modifying ``histocc/loss/__init__.py``.
    """
    if HAS_TORCH:
        from histocc.loss import order_invariant as oi_mod
        from histocc.loss import mixer as mx_mod
        return oi_mod, mx_mod

    if "histocc.loss" not in sys.modules:
        loss_pkg = types.ModuleType("histocc.loss")
        loss_pkg.__path__ = [str(REPO_ROOT / "histocc" / "loss")]
        sys.modules["histocc.loss"] = loss_pkg

    def _load(mod_name: str, file_path: Path):
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    oi_mod = _load("histocc.loss.order_invariant", REPO_ROOT / "histocc" / "loss" / "order_invariant.py")
    mx_mod = _load("histocc.loss.mixer", REPO_ROOT / "histocc" / "loss" / "mixer.py")
    return oi_mod, mx_mod


import finetune
from histocc.artifact_manifest import build_artifact_manifest
from histocc.attacker import AttackerClass, StackedAugmentationError
from histocc.augmentation import AugmentationPolicy, ControlledAugmenter
from histocc.dataloader import (
    BatchTokenizingCollator,
    PreparedOccupationDataset,
    TypedOccupationStore,
)
from histocc.evaluation_runner import preserve_model_training_mode
from histocc.formatter.constants import BOS_IDX, EOS_IDX, PAD_IDX
from histocc.formatter.general_purpose import construct_pst2_v2_formatter
from histocc.layers.decoder import compute_canine_downsampled_padding_mask
from histocc.negative_pool import NegativePoolRecord
from histocc.pst2_lookup import PST2Lookup
from histocc.samplers import JointSamplerConfig, JointStratifiedBatchSampler
from histocc.seq2seq_mixer_engine import (
    GradAccumWindowState,
    apply_grad_accum_step,
    build_training_checkpoint_state,
    capture_rng_states,
    compute_distributed_valid_mask,
    compute_partial_window_grad_rescale,
    grad_sync_context,
    restore_rng_states,
    restore_training_checkpoint_state,
)

oi_module, mixer_module = _load_loss_modules()
build_canonical_pst2_targets_and_masks = oi_module.build_canonical_pst2_targets_and_masks
normalize_grad_contribution_shares = mixer_module.normalize_grad_contribution_shares


# ---------------------------------------------------------------------------
# Pure-Python Mocks for Engine / Optimizer / AMP Scaler / DDP Tests
# ---------------------------------------------------------------------------


class _MockParam:
    def __init__(self, grad_val: float):
        self.grad = np.array([grad_val], dtype=np.float64)


class _MockModel:
    def __init__(self, grad_val: float = 1.0):
        self.param = _MockParam(grad_val)
        self.training = True
        self.no_sync_entries = 0

    def parameters(self):
        return [self.param]

    def state_dict(self):
        return {"w": float(self.param.grad[0])}

    def load_state_dict(self, sd):
        self.param.grad = np.array([sd["w"]], dtype=np.float64)

    def eval(self):
        self.training = False
        return self

    def train(self, mode: bool = True):
        self.training = bool(mode)
        return self

    def no_sync(self):
        model = self

        class _Ctx:
            def __enter__(self_inner):
                model.no_sync_entries += 1
                return None

            def __exit__(self_inner, exc_type, exc, tb):
                return False

        return _Ctx()


class _MockOptimizer:
    def __init__(self, model: _MockModel, lr: float = 1e-4):
        self.model = model
        self.param_groups = [{"lr": lr}]
        self.step_calls = 0
        self.zero_grad_calls = 0
        self.recorded_grads: list[float] = []

    def step(self):
        self.step_calls += 1
        self.recorded_grads.append(float(self.model.param.grad[0]))

    def zero_grad(self, set_to_none: bool = False):
        self.zero_grad_calls += 1
        self.model.param.grad = np.array([0.0], dtype=np.float64)

    def state_dict(self):
        return {"step_calls": self.step_calls, "lr": self.param_groups[0]["lr"]}

    def load_state_dict(self, sd):
        self.step_calls = int(sd["step_calls"])
        self.param_groups[0]["lr"] = float(sd["lr"])


class _MockScheduler:
    def __init__(self, lr: float = 1e-4):
        self.step_calls = 0
        self.base_lrs = [lr]
        self._last_lr = [lr]

    def step(self):
        self.step_calls += 1

    def state_dict(self):
        return {"step_calls": self.step_calls, "base_lrs": list(self.base_lrs)}

    def load_state_dict(self, sd):
        self.step_calls = int(sd["step_calls"])
        self.base_lrs = list(sd["base_lrs"])


class _MockGradScaler:
    """Simulates PyTorch AMP GradScaler with programmable overflow/skip behavior."""

    def __init__(self, initial_scale: float = 65536.0, skip_next: bool = False):
        self.scale_val = float(initial_scale)
        self.skip_next = bool(skip_next)
        self.unscale_calls = 0
        self.step_calls = 0
        self.update_calls = 0

    def get_scale(self) -> float:
        return self.scale_val

    def unscale_(self, optimizer):
        self.unscale_calls += 1

    def step(self, optimizer):
        self.step_calls += 1
        if not self.skip_next:
            optimizer.step()

    def update(self):
        self.update_calls += 1
        if self.skip_next:
            self.scale_val *= 0.5
            self.skip_next = False

    def state_dict(self):
        return {"scale": self.scale_val}

    def load_state_dict(self, sd):
        self.scale_val = float(sd["scale"])


def _build_synthetic_pst2_lookup() -> PST2Lookup:
    """Create a small synthetic PST2 lookup where UUID order differs from numeric order."""
    raw_entries = [
        # UUID '0000...' has higher numeric code 5,0,... while UUID 'ffff...' has lower numeric code 1,0,...
        {"id": "00000000-0000-0000-0000-000000000001", "code": "5,1,0,0,0,0,0,0", "name": "Code A (8-comp)"},
        {"id": "00000000-0000-0000-0000-000000000002", "code": "4,2,35,0,0,0,0,0,1", "name": "Code B (9-comp)"},
        {"id": "00000000-0000-0000-0000-000000000003", "code": "3,1,0,0,0,0,0,0", "name": "Code C"},
        {"id": "00000000-0000-0000-0000-000000000004", "code": "2,1,0,0,0,0,0,0", "name": "Code D"},
        {"id": "00000000-0000-0000-0000-000000000005", "code": "1,1,0,0,0,0,0,0", "name": "Code E"},
        {"id": "00000000-0000-0000-0000-000000000006", "code": "1,2,0,0,0,0,0,0", "name": "Code F"},
        {"id": "00000000-0000-0000-0000-000000000099", "code": "TBD", "name": "Unassigned"},
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(raw_entries, tmp)
        tmp_path = tmp.name
    try:
        return PST2Lookup.from_json_file(tmp_path)
    finally:
        os.unlink(tmp_path)


# ===========================================================================
# 1. Pure-Python Training Engine, AMP Guard & Restart Tests
# ===========================================================================


class TestStagedQuota(unittest.TestCase):
    @staticmethod
    def report(lang_recall=.92, **changes):
        gate = dict(f1=.91, recall=.92, double_recall=.90, code_recall=.66,
                    pair_exact=.32, multi_exact=.31, false_multiple=.02)
        gate.update(changes)
        return dict(overall=dict(gate=gate), by_lang={
            "en": dict(gate=dict(multi=50, recall=lang_recall)),
            "cy": dict(gate=dict(multi=0, recall=None)),
        })

    def test_pending_resume_and_regression(self):
        from histocc.quota_schedule import Curriculum
        c = Curriculum(dict(seed=42))
        for step in (2000, 4000, 4000, 6000):
            c.observe(step, self.report())
        self.assertEqual((c.pending, c.quota), ("reduce", .9))
        with self.assertRaises(ValueError):
            Curriculum.restore(dict(seed=43), c.state())
        saved = Curriculum.restore(c.config, c.state())
        saved.advance(6123)
        saved.advance(6123)
        self.assertEqual((saved.quota, saved.entered, saved.pending), (.5, 6123, ""))
        saved.observe(8000, self.report(lang_recall=.71))
        self.assertFalse(saved.pause)
        saved.observe(10000, self.report(pair_exact=.26))
        self.assertTrue(saved.pause)
        self.assertFalse(saved.pending)

    def test_explicit_transition_forks(self):
        from histocc.quota_schedule import Curriculum
        c = Curriculum(dict(control=False, late_accum=None))
        for step in (2000, 4000, 6000):
            c.observe(step, self.report())
        c.snapshot_action, c.snapshot_step = c.pending, 6123
        snapshot = c.state()
        control = Curriculum.restore(dict(control=True, late_accum=None), snapshot)
        treatment = Curriculum.restore(dict(control=False, late_accum=4), snapshot)
        self.assertEqual(treatment.quota, .5)
        self.assertFalse(treatment.accumulated)
        self.assertFalse(control.pending)
        for step in (8000, 10000):
            control.observe(step, self.report())
            control.advance(step)
        self.assertTrue(control.pause)
        self.assertEqual(control.quota, .9)
        self.assertEqual(c.state(), snapshot)

    def test_reject_unstable_unsupported_or_collapsed(self):
        from histocc.quota_schedule import Curriculum
        for bad in [dict(recall=0.), dict(false_multiple=1.), dict(f1=.94),
                    dict(pair_exact=None), dict(double_recall=.6), dict(code_recall=.15)]:
            c = Curriculum({})
            for step in range(2000, 12001, 2000):
                c.observe(step, self.report(**(bad if step % 4000 == 0 else {})))
                self.assertFalse(c.pending)
            self.assertTrue(c.pause)

    def test_separate_accumulation_and_quota_changes(self):
        from histocc.quota_schedule import Curriculum
        c = Curriculum(dict(late_accum=4))
        for step in range(2000, 14001, 2000):
            c.observe(step, self.report())
            c.advance(step)
        self.assertEqual([e["effective_step"] for e in c.transitions], [6001, 8001, 14001])
        self.assertEqual([e["quota"] for e in c.transitions], [.5, .5, .2])

    def test_consumed_cursor_wins_over_prefetched_position(self):
        from histocc.seq2seq_mixer_engine import _extract_sampler_state

        class Prefetched:
            def state_dict(self):
                return dict(cursor=25, epoch=3)

        state = _extract_sampler_state(Prefetched(), epoch=2, sampler_cursor=17)
        self.assertEqual(state, dict(cursor=17, epoch=2))



class TestGradAccumAndAmpGuard(unittest.TestCase):
    def test_partial_window_normalization_math(self):
        self.assertAlmostEqual(compute_partial_window_grad_rescale(4, 4), 1.0)
        self.assertAlmostEqual(compute_partial_window_grad_rescale(2, 4), 2.0)
        self.assertAlmostEqual(compute_partial_window_grad_rescale(1, 4), 4.0)
        self.assertAlmostEqual(compute_partial_window_grad_rescale(0, 4), 0.0)
        # Example-weighted normalization: sum of 48 example grads scaled by 1/1 -> divide by 48
        self.assertAlmostEqual(
            compute_partial_window_grad_rescale(
                2, 4, loss_divisor=1.0, actual_examples=48, normalize_by_examples=True
            ),
            1.0 / 48.0,
        )

    def test_partial_window_rescales_gradients_before_step(self):
        # Target grad_accum=4, but epoch ends after 2 microbatches with pre-divided grad = 2 * (g/4) = 0.5*g.
        # True mean over the 2 microbatches is g = 3.0 -> accumulated grad before flush is 1.5.
        model = _MockModel(grad_val=1.5)
        opt = _MockOptimizer(model)
        sched = _MockScheduler()

        res = apply_grad_accum_step(
            model=model,
            optimizer=opt,
            scheduler=sched,
            current_step=10,
            actual_microbatches=2,
            target_grad_accum_steps=4,
            examples_in_window=64,
            scaler=None,
        )
        self.assertTrue(res.step_taken)
        self.assertFalse(res.amp_step_skipped)
        self.assertAlmostEqual(res.grad_rescale_factor, 2.0)
        self.assertEqual(res.new_step, 11)
        self.assertTrue(res.scheduler_stepped)
        self.assertEqual(opt.step_calls, 1)
        self.assertEqual(sched.step_calls, 1)
        # Rescaled gradient observed by optimizer.step() must equal 3.0!
        self.assertAlmostEqual(opt.recorded_grads[0], 3.0)
        # Gradients cleared after update
        self.assertAlmostEqual(float(model.param.grad[0]), 0.0)

    def test_amp_skipped_step_guards_step_scheduler_and_phase_counters(self):
        model = _MockModel(grad_val=2.0)
        opt = _MockOptimizer(model, lr=1e-4)
        sched = _MockScheduler(lr=1e-4)
        scaler = _MockGradScaler(initial_scale=65536.0, skip_next=True)

        late_phase_state = {
            "enabled": False,
            "pending_switch": False,
            "grad_accum_steps": 1,
            "late_warmup_remaining": 0,
            "active_phase_index": 0,
            "batch_size": 32,
            "world_size": 1,
            "training_schedule": [
                {
                    "phase_name": "base",
                    "start_step": 0,
                    "end_step": 5,
                    "per_gpu_batch_size": 32,
                    "world_size": 1,
                    "grad_accum_steps": 1,
                    "global_micro_batch_size": 32,
                    "effective_batch_size": 32,
                    "lr_multiplier": 1.0,
                    "optimizer_steps_per_epoch": 10,
                },
                {
                    "phase_name": "late_1",
                    "start_step": 5,
                    "end_step": 10,
                    "per_gpu_batch_size": 32,
                    "world_size": 1,
                    "grad_accum_steps": 2,
                    "global_micro_batch_size": 32,
                    "effective_batch_size": 64,
                    "lr_multiplier": 0.5,
                    "optimizer_steps_per_epoch": 5,
                },
            ],
        }

        # Step 4 -> attempt step 5, but AMP overflows and skips!
        res_skip = apply_grad_accum_step(
            model=model,
            optimizer=opt,
            scheduler=sched,
            current_step=4,
            actual_microbatches=1,
            target_grad_accum_steps=1,
            scaler=scaler,
            late_phase_state=late_phase_state,
            is_main_process=False,
        )
        self.assertFalse(res_skip.step_taken)
        self.assertTrue(res_skip.amp_step_skipped)
        self.assertEqual(res_skip.new_step, 4)
        self.assertFalse(res_skip.scheduler_stepped)
        self.assertEqual(opt.step_calls, 0)
        self.assertEqual(sched.step_calls, 0)
        self.assertEqual(res_skip.prev_scaler_scale, 65536.0)
        self.assertEqual(res_skip.new_scaler_scale, 32768.0)
        # Phase transition at step 5 MUST NOT have triggered!
        self.assertEqual(late_phase_state["active_phase_index"], 0)
        self.assertEqual(late_phase_state["grad_accum_steps"], 1)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-4)

        # Now next step succeeds without overflow -> step advances to 5, scheduler steps, phase switches!
        model.param.grad = np.array([1.0])
        res_ok = apply_grad_accum_step(
            model=model,
            optimizer=opt,
            scheduler=sched,
            current_step=4,
            actual_microbatches=1,
            target_grad_accum_steps=1,
            scaler=scaler,
            late_phase_state=late_phase_state,
            is_main_process=False,
        )
        self.assertTrue(res_ok.step_taken)
        self.assertFalse(res_ok.amp_step_skipped)
        self.assertEqual(res_ok.new_step, 5)
        self.assertTrue(res_ok.scheduler_stepped)
        self.assertEqual(opt.step_calls, 1)
        self.assertEqual(sched.step_calls, 1)
        self.assertEqual(late_phase_state["active_phase_index"], 1)
        self.assertEqual(late_phase_state["grad_accum_steps"], 2)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.5e-4)

    def test_ddp_grad_sync_context_uses_no_sync_only_on_intermediate_microbatches(self):
        model = _MockModel()
        with grad_sync_context(model, should_sync=False):
            pass
        self.assertEqual(model.no_sync_entries, 1)
        with grad_sync_context(model, should_sync=True):
            pass
        self.assertEqual(model.no_sync_entries, 1)


class TestMidEpochRestartAndDDPValidMask(unittest.TestCase):
    def test_mid_epoch_restart_round_trip_sampler_rng_and_fingerprint(self):
        class _DummyDataset:
            def __init__(self, n: int):
                self.records = [
                    {
                        "record_id": f"r{i}",
                        "lang": "en" if i % 2 == 0 else "fr",
                        "source_family": f"fam_{i}",
                        "distinct_count": 2 if i % 3 == 0 else 1,
                    }
                    for i in range(n)
                ]

            def __len__(self):
                return len(self.records)

        ds = _DummyDataset(24)
        cfg = JointSamplerConfig(batch_size=4, seed=123, drop_last=False, yield_batches=True, auto_advance_epoch=False)
        sampler = JointStratifiedBatchSampler(ds, config=cfg, num_replicas=1, rank=0)
        sampler.set_epoch(2)

        # Full uninterrupted epoch 2 plan for ground-truth comparison
        full_batches = list(sampler.iter_rank_batches(epoch=2))
        self.assertEqual(len(full_batches), 6)

        # Consume 2 batches mid-epoch, seed RNGs, capture checkpoint state!
        random.seed(999)
        np.random.seed(999)
        it = iter(sampler)
        consumed_head = [next(it), next(it)]
        expected_next_rand = random.random()
        expected_next_np = float(np.random.rand())

        # Re-wind to exact pre-draw RNG state for checkpointing
        random.seed(999)
        np.random.seed(999)

        model = _MockModel(grad_val=4.25)
        opt = _MockOptimizer(model, lr=2e-5)
        opt.step_calls = 17
        sched = _MockScheduler(lr=2e-5)
        sched.step_calls = 17
        scaler = _MockGradScaler(initial_scale=16384.0)
        manifest = build_artifact_manifest(
            model_type="mix",
            input_profile="pst2_v2",
            label_map={"1,0,0,0,0,0,0,0,0": 0},
        )
        late_state = {"enabled": True, "grad_accum_steps": 2, "active_phase_index": 1, "gate_metric_history": [0.85]}

        ckpt = build_training_checkpoint_state(
            model=model,
            optimizer=opt,
            scheduler=sched,
            current_step=17,
            dataset_map_code_label={"1,0,0,0,0,0,0,0,0": 0},
            global_micro_step=34,
            epoch=2,
            scaler=scaler,
            train_sampler=sampler,
            split_fingerprint="sha256_split_abc",
            late_phase_state=late_state,
            artifact_manifest=manifest,
            best_val_metric=0.912,
            best_val_step=15,
        )

        # Scramble state & RNGs, then restore into fresh objects
        random.seed(1)
        np.random.seed(1)
        model2 = _MockModel(grad_val=0.0)
        opt2 = _MockOptimizer(model2, lr=1.0)
        sched2 = _MockScheduler(lr=1.0)
        scaler2 = _MockGradScaler(initial_scale=1.0)
        sampler2 = JointStratifiedBatchSampler(ds, config=cfg, num_replicas=1, rank=0)
        late_state2 = {"enabled": False, "grad_accum_steps": 1, "active_phase_index": 0, "gate_metric_history": []}

        # Mismatched split_fingerprint must be rejected!
        with self.assertRaises(ValueError):
            restore_training_checkpoint_state(
                ckpt,
                expected_split_fingerprint="sha256_DIFFERENT",
            )

        restored = restore_training_checkpoint_state(
            ckpt,
            model=model2,
            optimizer=opt2,
            scheduler=sched2,
            scaler=scaler2,
            train_sampler=sampler2,
            late_phase_state=late_state2,
            expected_split_fingerprint="sha256_split_abc",
            rank=0,
            restore_rng=True,
        )

        self.assertEqual(restored["step"], 17)
        self.assertEqual(restored["global_micro_step"], 34)
        self.assertEqual(restored["epoch"], 2)
        self.assertEqual(restored["sampler_cursor"], 2)
        self.assertTrue(restored["resumed_mid_epoch"])
        self.assertAlmostEqual(restored["best_val_metric"], 0.912)
        self.assertEqual(restored["best_val_step"], 15)
        self.assertEqual(opt2.step_calls, 17)
        self.assertEqual(sched2.step_calls, 17)
        self.assertEqual(scaler2.get_scale(), 16384.0)
        self.assertEqual(late_state2["grad_accum_steps"], 2)
        self.assertEqual(late_state2["active_phase_index"], 1)

        # RNG sequence matches bit-for-bit
        self.assertEqual(random.random(), expected_next_rand)
        self.assertEqual(float(np.random.rand()), expected_next_np)

        # Mid-epoch resumed sampler yields exact remaining 4 batches with zero overlap/drops!
        resumed_tail = list(sampler2)
        self.assertEqual(consumed_head + resumed_tail, full_batches)

    def test_distributed_valid_mask_excludes_ddp_padding_duplicates(self):
        # Dataset of 10 rows sharded across 4 ranks: each rank sees ceil(10/4) = 3 items
        total_valid = 0
        for rank in range(4):
            mask = compute_distributed_valid_mask(
                3,
                samples_seen_before_batch=0,
                rank=rank,
                world_size=4,
                total_dataset_size=10,
            )
            if rank in (0, 1):
                self.assertEqual(mask, [True, True, True])
            else:
                self.assertEqual(mask, [True, True, False])
            total_valid += sum(mask)
        self.assertEqual(total_valid, 10)


# ===========================================================================
# 2. Canonical PST2 Target / Stop / Forced-Padding Mask Tests (Pure Python)
# ===========================================================================


class TestCanonicalPST2TargetsAndMasks(unittest.TestCase):
    def setUp(self):
        self.lookup = _build_synthetic_pst2_lookup()
        self.formatter = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)

    def test_masks_for_0_1_2_3_4_5_codes(self):
        recs = self.lookup.records  # already sorted by UUID!
        c = [r.machine_code for r in recs]

        batch = build_canonical_pst2_targets_and_masks(
            code_sets=[
                [],                  # k = 0 (empty / no_signal)
                [c[0]],              # k = 1
                [c[0], c[1]],        # k = 2
                [c[0], c[1], c[2]],  # k = 3
                [c[0], c[1], c[2], c[3]],         # k = 4
                [c[0], c[1], c[2], c[3], c[4]],   # k = 5 (at capacity!)
            ],
            formatter=self.formatter,
            lookup=self.lookup,
            slot_capacity=5,
            block_size=9,
        )

        self.assertEqual(batch.distinct_counts.tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(batch.occupational_loss_mask.tolist(), [False, True, True, True, True, True])

        # k = 0: zero component tokens, zero stop tokens, all 45 forced pad
        self.assertEqual(int(batch.component_mask[0].sum()), 0)
        self.assertEqual(int(batch.stop_mask[0].sum()), 0)
        self.assertEqual(int(batch.forced_pad_mask[0].sum()), 45)
        self.assertTrue(np.all(batch.supervised_targets[0] == -100))

        # k = 1..4: active blocks 1..k supervised, exact stop token at block k+1 pos 0 = PAD_IDX,
        # all subsequent forced padding masked!
        for k in (1, 2, 3, 4):
            cutoff = k * 9
            self.assertEqual(int(batch.component_mask[k].sum()), cutoff)
            self.assertTrue(np.all(batch.component_mask[k, :cutoff]))
            self.assertFalse(np.any(batch.component_mask[k, cutoff:]))

            self.assertEqual(int(batch.stop_mask[k].sum()), 1)
            self.assertTrue(bool(batch.stop_mask[k, cutoff]))
            self.assertEqual(int(batch.supervised_targets[k, cutoff]), PAD_IDX)

            expected_forced = 45 - (cutoff + 1)
            self.assertEqual(int(batch.forced_pad_mask[k].sum()), expected_forced)
            self.assertTrue(np.all(batch.forced_pad_mask[k, cutoff + 1:]))
            self.assertTrue(np.all(batch.supervised_targets[k, cutoff + 1:] == -100))

        # k = 5 (at capacity): all 45 component tokens supervised, ZERO stop tokens, ZERO forced pad!
        self.assertEqual(int(batch.component_mask[5].sum()), 45)
        self.assertEqual(int(batch.stop_mask[5].sum()), 0)
        self.assertEqual(int(batch.forced_pad_mask[5].sum()), 0)
        self.assertFalse(np.any(batch.supervised_targets[5] == -100))

    def test_repeated_unknown_tbd_overflow_and_uuid_canonical_order(self):
        # UUID 0000...0001 -> 5,1,0,0,0,0,0,0,0; UUID 0000...0005 -> 1,1,0,0,0,0,0,0,0
        # Canonical UUID order MUST place 5,1,... BEFORE 1,1,... (proving UUID order, not lexicographic!).
        recs = self.lookup.records
        c = [r.machine_code for r in recs]

        batch = build_canonical_pst2_targets_and_masks(
            code_sets=[
                # Repeated code (both 8-comp & 9-comp forms) + reversed UUID order
                ["1,1,0,0,0,0,0,0", "5,1,0,0,0,0,0,0", "5,1,0,0,0,0,0,0,0"],
                # Unknown code -> quarantined & masked
                ["9,9,9,9,9,9,9,9,9"],
                # TBD -> quarantined & masked
                ["TBD"],
                # 6 distinct codes > slot_capacity=5 -> overflow & masked
                [c[0], c[1], c[2], c[3], c[4], c[5]],
            ],
            formatter=self.formatter,
            lookup=self.lookup,
            slot_capacity=5,
            block_size=9,
        )

        self.assertEqual(batch.dispositions, ("valid", "quarantined", "quarantined", "overflow"))
        self.assertEqual(batch.occupational_loss_mask.tolist(), [True, False, False, False])
        self.assertEqual(batch.distinct_counts.tolist(), [2, 0, 0, 0])
        # Verify canonical UUID order: UUID 1 (5,1,...) precedes UUID 5 (1,1,...)!
        self.assertEqual(
            batch.canonical_codes[0],
            ("5,1,0,0,0,0,0,0,0", "1,1,0,0,0,0,0,0,0"),
        )

    def test_all_single_all_multiple_and_all_masked_batches(self):
        c = [r.machine_code for r in self.lookup.records]

        all_single = build_canonical_pst2_targets_and_masks(
            code_sets=[[c[0]], [c[1]], [c[2]]],
            formatter=self.formatter,
            lookup=self.lookup,
        )
        self.assertEqual(all_single.valid_row_count, 3)
        self.assertEqual(all_single.component_token_count, 27)
        self.assertEqual(all_single.stop_token_count, 3)

        all_multi = build_canonical_pst2_targets_and_masks(
            code_sets=[[c[0], c[1]], [c[2], c[3], c[4]]],
            formatter=self.formatter,
            lookup=self.lookup,
        )
        self.assertEqual(all_multi.valid_row_count, 2)
        self.assertEqual(all_multi.component_token_count, 45)
        self.assertEqual(all_multi.stop_token_count, 2)

        all_masked = build_canonical_pst2_targets_and_masks(
            code_sets=[[], ["TBD"], None],
            formatter=self.formatter,
            lookup=self.lookup,
        )
        self.assertEqual(all_masked.valid_row_count, 0)
        self.assertEqual(all_masked.component_token_count, 0)
        self.assertEqual(all_masked.stop_token_count, 0)


# ===========================================================================
# 3. CANINE Downsampled Padding Mask Math (Pure Python)
# ===========================================================================


class TestCanineDownsampledPaddingMask(unittest.TestCase):
    def test_same_length_and_4x_downsampling(self):
        # 1-to-1 length (upsampled CANINE last_hidden_state)
        attn = [[1, 1, 1, 0, 0], [1, 0, 0, 0, 0]]
        m_same = compute_canine_downsampled_padding_mask(attn, memory_len=5)
        self.assertEqual(m_same.tolist(), [[False, False, False, True, True], [False, True, True, True, True]])

        # 4x downsampling: 128 -> 32; row 0 has 5 valid tokens -> windows 0 ([0:4]) and 1 ([4:8]) valid!
        attn_128 = np.zeros((2, 128), dtype=np.int64)
        attn_128[0, :5] = 1
        attn_128[1, :4] = 1
        m_32 = compute_canine_downsampled_padding_mask(attn_128, memory_len=32, downsampling_rate=4)
        self.assertEqual(m_32.shape, (2, 32))
        self.assertEqual(m_32[0, :3].tolist(), [False, False, True])
        self.assertTrue(np.all(m_32[0, 2:]))
        self.assertEqual(m_32[1, :2].tolist(), [False, True])
        self.assertTrue(np.all(m_32[1, 1:]))

    def test_short_inputs_non_divisible_and_all_pad_guard(self):
        # Short input smaller than downsampling_rate=4 (3 -> 1)
        m_short = compute_canine_downsampled_padding_mask([[1, 1, 0]], memory_len=1, downsampling_rate=4)
        self.assertEqual(m_short.tolist(), [[False]])

        # Non-divisible 10 -> 3 with rate 4: windows [0:4], [4:8], [8:10]
        m_10_3 = compute_canine_downsampled_padding_mask(
            [[1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]],
            memory_len=3,
            downsampling_rate=4,
        )
        self.assertEqual(m_10_3.tolist(), [[False, True, True], [False, False, True]])

        # Proportional fallback 5 -> 4
        m_5_4 = compute_canine_downsampled_padding_mask([[1, 1, 0, 0, 0]], memory_len=4)
        self.assertEqual(m_5_4.tolist(), [[False, False, True, True]])

        # All-zero attention mask safety guard: position 0 MUST remain False (never all-True NaN!)
        m_zero = compute_canine_downsampled_padding_mask([[0, 0, 0, 0, 0, 0, 0, 0]], memory_len=2, downsampling_rate=4)
        self.assertEqual(m_zero.tolist(), [[False, True]])


# ===========================================================================
# 4. Typed Store, Prepared Dataset, Collator & D1/N3 Guardrails (Pure Python)
# ===========================================================================


class TestTypedStoreDatasetAndCollator(unittest.TestCase):
    def test_store_dataset_collator_and_augmentation_guards(self):
        fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        label_map = {
            "1,0,0,0,0,0,0,0,0": 0,
            "2,0,0,0,0,0,0,0,0": 1,
            "3,0,0,0,0,0,0,0,0": 2,
        }
        with tempfile.TemporaryDirectory() as td:
            csv_path = os.path.join(td, "prepared.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write(
                    "occ1,pst2_1,pst2_2,pst2_3,pst2_4,pst2_5,lang,RowID,"
                    "disposition,occupational_loss_mask,distinct_count,sparse_flat_ids,Year,source\n"
                )
                f.write(
                    '"Smith, Baker","1,0,0,0,0,0,0,0,0","2,0,0,0,0,0,0,0,0",,,,en,row1,valid,1,2,0;1,NA,census\n'
                )
                f.write(
                    '"NA","3,0,0,0,0,0,0,0,0",,,,,en,row2,valid,1,1,2,NA,census\n'
                )

            neg = NegativePoolRecord(
                record_id="neg_1",
                text="xzqv bnm",
                lang="en",
                script="latin",
                pool_kind="real",
                outcome="no_signal",
                source="audit",
                origin="real_audit",
                is_synthetic=False,
                generator="none",
                generator_family="real",
                parent_id="neg_fam_1",
                review_status="reviewed",
            )
            hard_pos = NegativePoolRecord(
                record_id="hp_1",
                text="xqz smith 17",
                lang="en",
                script="latin",
                pool_kind="hard_positive",
                outcome="usable",
                source="audit",
                origin="hard_positive",
                is_synthetic=False,
                generator="none",
                generator_family="hard_pos",
                parent_id="hp_fam_1",
                review_status="reviewed",
                targets=("1,0,0,0,0,0,0,0,0",),
            )

            store = TypedOccupationStore.from_csv(
                csv_path,
                formatter=fmt,
                map_code_label=label_map,
                negative_records=[neg, hard_pos],
                reviewed_usable_ids={"row1"},
            )
            self.assertEqual(len(store), 4)
            # Literal 'NA' preserved (never coerced to NaN/empty!)
            self.assertEqual(store.raw_texts[1], "NA")
            # Occupational masks: valid, valid, no_signal (False), hard_positive (True)
            self.assertEqual(store.occupational_loss_mask.tolist(), [True, True, False, True])
            # Abstention targets: row1 reviewed usable=0, row2 unreviewed=-1, neg_1=1, hp_1=0
            self.assertEqual(store.abstention_targets.tolist(), [0, -1, 1, 0])

            # ControlledAugmenter active on val split must raise ValueError!
            active_aug = ControlledAugmenter(AugmentationPolicy.default_pilot(split="train"))
            with self.assertRaises(ValueError):
                PreparedOccupationDataset(store, fmt, training=False, controlled_augmenter=active_aug)

            # Stacked active legacy Attacker + active ControlledAugmenter must raise StackedAugmentationError!
            legacy_att = AttackerClass(alt_prob=0.3, n_trans=3, enabled=True)
            with self.assertRaises(StackedAugmentationError):
                PreparedOccupationDataset(
                    store,
                    fmt,
                    training=True,
                    controlled_augmenter=active_aug,
                    legacy_attacker=legacy_att,
                )

            # Clean training dataset + batch collator scattering sparse IDs -> dense float32
            ds_train = PreparedOccupationDataset(
                store,
                fmt,
                training=True,
                controlled_augmenter=ControlledAugmenter(AugmentationPolicy.clean_baseline()),
            )
            collator = BatchTokenizingCollator(None, num_classes_flat=3, max_input_len=32, return_tensors="np")
            batch = collator([ds_train[0], ds_train[1], ds_train[2], ds_train[3]])

            self.assertEqual(batch["targets_linear"].dtype, np.float32)
            self.assertEqual(batch["targets_linear"].shape, (4, 3))
            self.assertEqual(batch["targets_linear"][0].tolist(), [1.0, 1.0, 0.0])
            self.assertEqual(batch["targets_linear"][1].tolist(), [0.0, 0.0, 1.0])
            self.assertEqual(batch["targets_linear"][2].tolist(), [0.0, 0.0, 0.0])
            self.assertEqual(batch["targets_linear"][3].tolist(), [1.0, 0.0, 0.0])
            self.assertEqual(batch["gold_num_codes"].tolist(), [2, 1, 0, 1])

            # JointStratifiedBatchSampler works directly on PreparedOccupationDataset with single-process set_epoch!
            sampler = JointStratifiedBatchSampler(
                ds_train,
                config=JointSamplerConfig(batch_size=2, seed=7, yield_batches=True, auto_advance_epoch=False),
                num_replicas=1,
                rank=0,
            )
            sampler.set_epoch(0)
            batches_e0 = list(sampler)
            self.assertTrue(len(batches_e0) > 0)

    def test_prepared_dataset_rejects_overlength_augmentation(self):
        fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        label_map = {"1,0,0,0,0,0,0,0,0": 0}
        with tempfile.TemporaryDirectory() as td:
            csv_path = os.path.join(td, "long.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write(
                    "occ1,pst2_1,pst2_2,pst2_3,pst2_4,pst2_5,lang,RowID,"
                    "disposition,occupational_loss_mask,distinct_count,sparse_flat_ids\n"
                )
                f.write('"smith","1,0,0,0,0,0,0,0,0",,,,,en,r1,valid,1,1,0\n')
            store = TypedOccupationStore.from_csv(csv_path, formatter=fmt, map_code_label=label_map)

            class _OverlengthAug:
                is_legacy_attacker = False
                enabled = True
                is_training_split = True

                def augment(self, record, *, epoch=0, draw_idx=0):
                    return types.SimpleNamespace(
                        text="x" * 200,  # exceeds 128-token CANINE cap!
                        lang=record.lang,
                        targets=record.targets,
                        operator="ocr_handwriting",
                        parent_ids=(record.record_id,),
                        modified=True,
                    )

            ds = PreparedOccupationDataset(
                store,
                fmt,
                max_input_len=128,
                training=True,
                controlled_augmenter=_OverlengthAug(),  # type: ignore[arg-type]
            )
            item = ds[0]
            # Overlength modified augmentation MUST be rejected, falling back to original!
            self.assertEqual(item["model_input"], "en[SEP]smith")


# ===========================================================================
# 5. finetune.py Helpers, CLI Validation & Sbatch Sanitization Checks
# ===========================================================================


class TestFinetuneAndSbatchExample(unittest.TestCase):
    def test_build_dataloader_kwargs_zero_vs_positive_workers(self):
        # num_workers=0 MUST omit prefetch_factor and persistent_workers while honoring pin_memory
        kw0 = finetune.build_dataloader_kwargs(
            num_workers=0,
            pin_memory=True,
            prefetch_factor=16,
            persistent_workers=True,
        )
        self.assertEqual(kw0, {"num_workers": 0, "pin_memory": True})
        self.assertNotIn("prefetch_factor", kw0)
        self.assertNotIn("persistent_workers", kw0)

        # num_workers>0 MUST honor pin_memory, prefetch_factor (e.g. 16, NOT hardcoded 4!), persistent_workers
        kw8 = finetune.build_dataloader_kwargs(
            num_workers=8,
            pin_memory=True,
            prefetch_factor=16,
            persistent_workers=True,
        )
        self.assertEqual(
            kw8,
            {
                "num_workers": 8,
                "pin_memory": True,
                "persistent_workers": True,
                "prefetch_factor": 16,
            },
        )

        # pin_memory=False and persistent_workers=False respected too
        kw4 = finetune.build_dataloader_kwargs(
            num_workers=4,
            pin_memory=False,
            prefetch_factor=None,
            persistent_workers=False,
        )
        self.assertEqual(kw4, {"num_workers": 4, "pin_memory": False})

    def test_finetune_imports_load_states_directly_from_histocc_utils_io(self):
        src = (REPO_ROOT / "finetune.py").read_text(encoding="utf-8")
        self.assertNotIn("from train_mixer import load_states", src)
        self.assertIn("from histocc.utils.io import", src)
        self.assertIn("load_states", src)
        from histocc.utils.io import load_states as io_load_states
        self.assertIs(finetune.load_states, io_load_states)

    def test_finetune_cli_pst2_v2_contracts_and_resume_mode(self):
        # Missing --all-codes-col under pst2_v2 with --all-codes-file MUST fail
        with self.assertRaises(ValueError):
            finetune.parse_args(
                ["--input-profile", "pst2_v2", "--all-codes-file", "scheme.csv"]
            )

        # --drop-bad-labels under pst2_v2 MUST fail
        with self.assertRaises(ValueError):
            finetune.parse_args(
                ["--input-profile", "pst2_v2", "--drop-bad-labels"]
            )

        # --min-multi-target-quota < 0.90 under pst2_v2 MUST fail
        from histocc.samplers import MultiTargetQuotaError

        with self.assertRaises(MultiTargetQuotaError):
            finetune.parse_args(
                ["--input-profile", "pst2_v2", "--min-multi-target-quota", "0.5"]
            )
        with self.assertRaises(MultiTargetQuotaError):
            finetune.parse_args(
                ["--input-profile", "pst2_v2", "--min-double-ratio", "0.5"]
            )
        # Disabling quota enforcement, non-quota sampler, or conflicting negative share MUST fail
        with self.assertRaises(MultiTargetQuotaError):
            finetune.parse_args(
                ["--input-profile", "pst2_v2", "--no-enforce-min-multi-target-quota"]
            )
        with self.assertRaises(MultiTargetQuotaError):
            finetune.parse_args(
                ["--input-profile", "pst2_v2", "--sampler-mode", "default"]
            )
        with self.assertRaises(MultiTargetQuotaError):
            finetune.parse_args(
                ["--input-profile", "pst2_v2", "--max-negative-share", "0.20"]
            )
        # >5 target columns or block_size != 9 under pst2_v2 MUST fail
        with self.assertRaises(ValueError):
            finetune.parse_args(
                ["--input-profile", "pst2_v2", "--target-cols", "pst2_1", "pst2_2", "pst2_3", "pst2_4", "pst2_5", "pst2_6"]
            )
        with self.assertRaises(ValueError):
            finetune.parse_args(
                ["--input-profile", "pst2_v2", "--block-size", "8"]
            )

        # Valid pst2_v2 CLI args resolve defaults cleanly (preserving binding >=0.90 quota!)
        args = finetune.parse_args(
            [
                "--input-profile", "pst2_v2",
                "--all-codes-file", "scheme.csv",
                "--all-codes-col", "label",
                "--pst2-lookup", "PST2_Code_Lookup.json",
                "--expected-lookup-sha256", "83a66e9ca300c671f921ab2e3e94e5a3c440a2d654eb8c4126988dd1549cdc12",
                "--rebuild-cache",
                "--resume-mode", "init",
                "--only-encoder",
                "--language-col", "lang",
                "--use-encoder-padding-mask",
                "--enable-count-head",
                "--enable-abstention-head",
                "--augmentation-mode", "controlled_pilot",
            ]
        )
        self.assertEqual(args.block_size, 9)
        self.assertEqual(args.sampler_mode, "joint_stratified")
        self.assertEqual(args.sampler_phase, "multi_target_quota")
        self.assertEqual(args.loss_objective, "canonical_pst2")
        self.assertTrue(args.eval_free_decoding)
        self.assertTrue(args.enforce_min_multi_target_quota)
        self.assertAlmostEqual(args.min_multi_target_quota, 0.9)
        self.assertAlmostEqual(args.min_double_ratio, 0.9)
        # Encoder-only warm start initializes decoder randomly -> must NOT require/measure random step-0 baseline!
        self.assertFalse(args.require_measured_baseline)
        self.assertFalse(args.measure_baseline_before_train)
        self.assertEqual(finetune.resolve_resume_mode(args.resume_mode, only_encoder=True), "init_encoder")
        self.assertEqual(finetune.resolve_resume_mode("init", only_encoder=False), "init_weights")

        # Default pst2_v2 augmentation mode is clean_baseline (safe without leakage guard maps).
        default_v2_args = finetune.parse_args(["--input-profile", "pst2_v2"])
        self.assertEqual(default_v2_args.augmentation_mode, "clean_baseline")
        clean_aug = finetune.build_controlled_augmenter_from_args(default_v2_args, is_training_split=True)
        self.assertIsNotNone(clean_aug)
        assert clean_aug is not None
        self.assertFalse(clean_aug.policy.has_active_text_operators)

        # Active controlled_pilot MUST NOT bypass required heldout_grouping_keys / known_title_targets guards!
        from histocc.augmentation import AugmentationGuardError
        from histocc.input_profiles import make_grouping_key

        with self.assertRaises(AugmentationGuardError):
            finetune.build_controlled_augmenter_from_args(args, is_training_split=True)
        with self.assertRaises(AugmentationGuardError):
            finetune.build_controlled_augmenter_from_args(
                args,
                is_training_split=True,
                heldout_grouping_keys={make_grouping_key("tailor", "en")},
                known_title_targets={},
            )
        with self.assertRaises(AugmentationGuardError):
            finetune.build_controlled_augmenter_from_args(
                args,
                is_training_split=True,
                heldout_grouping_keys=set(),
                known_title_targets={make_grouping_key("farmer", "en"): frozenset({"1,1,0,0,0,0,0,0,0"})},
            )

        # With required guard maps supplied, build_controlled_augmenter_from_args succeeds and still blocks stacking!
        aug = finetune.build_controlled_augmenter_from_args(
            args,
            is_training_split=True,
            heldout_grouping_keys={make_grouping_key("tailor", "en")},
            known_title_targets={make_grouping_key("farmer", "en"): frozenset({"1,1,0,0,0,0,0,0,0"})},
        )
        self.assertIsNotNone(aug)
        assert aug is not None
        self.assertTrue(aug.enabled)
        self.assertTrue(aug.policy.is_training_split)
        self.assertTrue(aug.policy.has_active_text_operators)
        with self.assertRaises(StackedAugmentationError):
            finetune.build_controlled_augmenter_from_args(
                args,
                is_training_split=True,
                heldout_grouping_keys={make_grouping_key("tailor", "en")},
                known_title_targets={make_grouping_key("farmer", "en"): frozenset({"1,1,0,0,0,0,0,0,0"})},
                legacy_attacker=AttackerClass(alt_prob=0.3, n_trans=3, enabled=True),
            )

    def test_sbatch_example_sanitized_and_complete(self):
        sbatch_path = REPO_ROOT / "slurm_finetune_pst2_v2.example.sbatch"
        self.assertTrue(sbatch_path.is_file(), "slurm_finetune_pst2_v2.example.sbatch must exist")
        content = sbatch_path.read_text(encoding="utf-8")

        # Zero machine-specific or user-specific paths/accounts!
        for forbidden in ("adl38", "LITVINE", "/rds/", "/home/", "occ_venv", "rhel8", "ampere", "ib0"):
            self.assertNotIn(forbidden, content, f"Forbidden site-specific token found: {forbidden}")

        # Required separate env vars
        for var_name in (
            "ALLOWED_DATA_ROOT",
            "DATA",
            "SCHEME",
            "PST2_LOOKUP",
            "EXPECTED_LOOKUP_SHA256",
            "OUT",
            "INIT_CKPT",
            "MIN_MULTI_TARGET_QUOTA",
        ):
            self.assertIn(var_name, content, f"Expected separate env var {var_name}")

        # Required PST2 v2 flags & settings (including Req 2 provenance & Req 3 >=0.90 quota + baseline gate)
        for required in (
            "--input-profile pst2_v2",
            "--allowed-data-root",
            "pst2_1 pst2_2 pst2_3 pst2_4 pst2_5",
            "--block-size 9",
            "--use-within-block-sep",
            "--all-codes-col label",
            "--sampler-mode joint_stratified",
            'SAMPLER_PHASE=${SAMPLER_PHASE:-"multi_target_quota"}',
            "--min-multi-target-quota",
            "--enforce-min-multi-target-quota",
            'SAMPLER_MAX_MULTI_CODE_SHARE=${SAMPLER_MAX_MULTI_CODE_SHARE:-1.0}',
            'AUGMENTATION_MODE=${AUGMENTATION_MODE:-"clean_baseline"}',
            "--require-measured-baseline",
            "--augmentation-mode",
            "--loss-objective canonical_pst2",
            "out/final_training_data.csv",
            "out/_preview/final_training_data.csv",
            "out/pst2_scheme.csv",
            "out/_preview/pst2_scheme.csv",
        ):
            self.assertIn(required, content, f"Missing required PST2 v2 flag/setting: {required}")

        # Must NOT reference obsolete non-existent assembler paths.
        for obsolete_path in ("prepared_pst2_v2", "pst2_scheme_v2.csv"):
            self.assertNotIn(obsolete_path, content, f"Obsolete path token found: {obsolete_path}")

        # Must NOT include legacy post-batch replacement flags, silent bad-label dropping,
        # or unconditional random step-0 baseline measurement in command lines.
        non_comment_lines = "\n".join(
            line for line in content.splitlines() if not line.lstrip().startswith("#")
        )
        self.assertNotIn("--min-double-ratio", non_comment_lines)
        self.assertNotIn("--debug-double-assert-min-ratio", non_comment_lines)
        self.assertNotIn("--drop-bad-labels", non_comment_lines)
        self.assertNotIn("--measure-baseline-before-train", non_comment_lines)

    def test_strict_provenance_boundary_llm_train_only_cache_and_legacy_clobber_guards(self):
        from histocc.provenance import (
            ProvenanceError,
            validate_no_occpast_occupational_path,
            validate_repo_data_path,
            validate_save_path_no_legacy_clobber,
            verify_zero_split_overlap,
        )
        from histocc.target_prep import (
            DISPOSITION_OVERFLOW,
            DISPOSITION_QUARANTINED,
            DISPOSITION_VALID,
            prepare_and_write_finetuning_data,
            prepare_targets,
        )
        from histocc.artifact_manifest import CacheManifestMismatchError

        # 1. Forbidden paths rejected: OCCPAST Data/, histocc/Data/, OLD_PST_data, external paths, symlinks, URLs.
        for bad_path in (
            REPO_ROOT / "Data" / "Key.csv",
            REPO_ROOT / "histocc" / "Data" / "TOYDATA.csv",
            REPO_ROOT / "predictions" / "OLD_PST_data" / "adversarial_data" / "merged_results.csv",
            "https://example.com/external_occupations.csv",
            "hf://datasets/some/occupations",
        ):
            with self.assertRaises(ProvenanceError):
                validate_no_occpast_occupational_path(bad_path, role="dataset")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            allowed_repo = tmp_root / "pst2-training-pipeline"
            allowed_repo.mkdir()
            outside_dir = tmp_root / "external_data"
            outside_dir.mkdir()
            outside_csv = outside_dir / "outside.csv"
            outside_csv.write_text("occ1,pst2_1,lang\nsmith,1,1,1,0,0,0,0,0,en\n", encoding="utf-8")

            # External path outside allowed_repo rejected!
            with self.assertRaises(ProvenanceError):
                validate_repo_data_path(outside_csv, allowed_data_root=allowed_repo, role="dataset")

            # Symlink inside allowed_repo escaping to outside_csv rejected!
            escape_link = allowed_repo / "escape.csv"
            os.symlink(outside_csv, escape_link)
            with self.assertRaises(ProvenanceError):
                validate_repo_data_path(escape_link, allowed_data_root=allowed_repo, role="dataset")

            # Disallowed subdirs (review/, updates/, _archive/, negatives/ for supervised) rejected!
            for subdir in ("review", "updates", "_archive", "negatives"):
                d = allowed_repo / subdir
                d.mkdir(exist_ok=True)
                f = d / "file.csv"
                f.write_text("x\n", encoding="utf-8")
                with self.assertRaises(ProvenanceError):
                    validate_repo_data_path(f, allowed_data_root=allowed_repo, role="dataset")

            # 2. LLM training data/ train-only integration + HISCO/OCCMOD-derived label rejection + >5 overflow quarantine!
            llm_dir = allowed_repo / "LLM training data"
            llm_dir.mkdir()
            lookup_path = allowed_repo / "PST2_Code_Lookup.json"
            lookup_entries = [
                {"id": f"00000000-0000-0000-0000-00000000000{k}", "code": f"{k},1,0,0,0,0,0,0", "name": f"Code {k}"}
                for k in range(1, 7)
            ]
            lookup_path.write_text(json.dumps(lookup_entries), encoding="utf-8")
            lookup = PST2Lookup.from_json_file(lookup_path)
            fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)

            dataset_csv = llm_dir / "accepted_train_and_holdouts.csv"
            dataset_csv.write_text(
                "RowID,lang,occ1,pst2_1,pst2_2,pst2_3,pst2_4,pst2_5,pst2_6,split,train_only,source,label_source,family_id\n"
                'llm_1,en,"farmer and baker","1,1,0,0,0,0,0,0","2,1,0,0,0,0,0,0",,,,,train,1,"LLM training data",explicit_pst2,fam_llm_1\n'
                'hisco_derived,en,"crosswalked smith","1,1,0,0,0,0,0,0",,,,,,train,1,"LLM training data",hisco_crosswalk,fam_bad_1\n'
                'occmod_derived,en,"occmod smith","2,1,0,0,0,0,0,0",,,,,,train,1,"LLM training data",occmod_derived,fam_bad_2\n'
                'over6,en,"six jobs","1,1,0,0,0,0,0,0","2,1,0,0,0,0,0,0","3,1,0,0,0,0,0,0","4,1,0,0,0,0,0,0","5,1,0,0,0,0,0,0","6,1,0,0,0,0,0,0",train,0,core,explicit_pst2,fam_over6\n'
                'val_1,en,"tailor","3,1,0,0,0,0,0,0",,,,,,val,0,core,explicit_pst2,fam_val_1\n',
                encoding="utf-8",
            )
            prep = prepare_targets(
                dataset_csv,
                profile="pst2_v2",
                lookup=lookup,
                formatter=fmt,
                allowed_data_root=allowed_repo,
            )
            by_id = {r.row_id: r for r in prep.records}
            self.assertEqual(by_id["llm_1"].disposition, DISPOSITION_VALID)
            self.assertEqual(by_id["llm_1"].distinct_count, 2)
            self.assertEqual(by_id["hisco_derived"].disposition, DISPOSITION_QUARANTINED)
            self.assertIn("disallowed_derived_pst2_label", by_id["hisco_derived"].issues)
            self.assertEqual(by_id["occmod_derived"].disposition, DISPOSITION_QUARANTINED)
            self.assertIn("disallowed_derived_pst2_label", by_id["occmod_derived"].issues)
            self.assertEqual(by_id["over6"].disposition, DISPOSITION_OVERFLOW)
            self.assertEqual(by_id["over6"].distinct_count, 6)

            # Train-only LLM row leaked into val/cal/test MUST raise ProvenanceError!
            with self.assertRaises(ProvenanceError):
                verify_zero_split_overlap(
                    {
                        "train": [{"RowID": "t1", "family_id": "f1", "occ1": "smith", "lang": "en"}],
                        "val": [{"RowID": "llm_leak", "family_id": "f2", "occ1": "baker", "lang": "en", "train_only": "1"}],
                    }
                )

            # 3. Cache fingerprint invalidation + output path legacy clobber protection!
            save_out = tmp_root / "new_pst2_v2_run"
            art = prepare_and_write_finetuning_data(
                dataset_csv,
                save_path=save_out,
                profile="pst2_v2",
                lookup=lookup,
                formatter=fmt,
                allowed_data_root=allowed_repo,
                require_explicit_splits=True,
            )
            self.assertFalse(art.reused_cache)
            # Mutate input dataset -> stale cache MUST NOT be silently reused!
            dataset_csv.write_text(
                dataset_csv.read_text(encoding="utf-8")
                + 'train_extra,en,"carpenter","4,1,0,0,0,0,0,0",,,,,,train,0,core,explicit_pst2,fam_extra\n',
                encoding="utf-8",
            )
            with self.assertRaises(CacheManifestMismatchError):
                prepare_and_write_finetuning_data(
                    dataset_csv,
                    save_path=save_out,
                    profile="pst2_v2",
                    lookup=lookup,
                    formatter=fmt,
                    allowed_data_root=allowed_repo,
                    require_explicit_splits=True,
                    rebuild_cache=False,
                )

            # Output path inside OCCPAST or existing legacy unmanifested checkpoint dir MUST be blocked!
            with self.assertRaises(ProvenanceError):
                validate_save_path_no_legacy_clobber(
                    REPO_ROOT / "Data" / "pst2" / "mixer-pst2_legacy",
                    resume_mode="auto",
                    input_profile="pst2_v2",
                )
            legacy_ckpt_dir = tmp_root / "legacy_ckpt_dir"
            legacy_ckpt_dir.mkdir()
            (legacy_ckpt_dir / "last.bin").write_bytes(b"legacy-checkpoint")
            with self.assertRaises(ProvenanceError):
                validate_save_path_no_legacy_clobber(
                    legacy_ckpt_dir,
                    resume_mode="auto",
                    input_profile="pst2_v2",
                )
            with self.assertRaises(ProvenanceError):
                validate_save_path_no_legacy_clobber(
                    legacy_ckpt_dir,
                    resume_mode="init_encoder",
                    input_profile="pst2_v2",
                )

            # 4. Unmanifested legacy checkpoint rejected by load_states under pst2_v2!
            from histocc.artifact_manifest import ArtifactManifestError
            from histocc.utils.io import _verify_checkpoint_manifest_compatibility

            v2_manifest = build_artifact_manifest(
                model_type="mix",
                input_profile="pst2_v2",
                formatter=fmt,
                lookup=lookup,
            )
            with self.assertRaises(ArtifactManifestError):
                _verify_checkpoint_manifest_compatibility(
                    legacy_ckpt_dir / "last.bin",
                    {"model": {}, "step": 10},
                    v2_manifest,
                )

            # 5. Legacy dataloader / train / train_mixer / adversarial_occupations PST2 boundary guards!
            from histocc.dataloader import datasets as legacy_datasets_fn
            from histocc.dataloader import save_tmp as legacy_save_tmp
            from histocc.dataloader import train_path, val_path

            with self.assertRaises(ProvenanceError):
                train_path("pst2")
            with self.assertRaises(ProvenanceError):
                val_path("pst2_v2")
            with self.assertRaises(ProvenanceError):
                legacy_datasets_fn(1, 1, 1, None, None, 128, 10, 0.0, "pst2")
            with self.assertRaises(ProvenanceError):
                legacy_save_tmp(None, None, None, path=str(REPO_ROOT / "Data" / "Tmp_train"))

            # TypedOccupationStore rejects non-9 component width under pst2_v2!
            bad_fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
            bad_fmt.block_size = 8
            with self.assertRaises(ValueError):
                TypedOccupationStore.from_csv(
                    art.train_csv_path,
                    formatter=bad_fmt,
                    map_code_label=art.label_map,
                    profile="pst2_v2",
                )

            # Verify train.py, train_mixer.py, and adversarial_occupations.py enforce provenance guards.
            train_src = (REPO_ROOT / "train.py").read_text(encoding="utf-8")
            self.assertIn("ProvenanceError", train_src)
            tm_src = (REPO_ROOT / "train_mixer.py").read_text(encoding="utf-8")
            self.assertIn("validate_repo_data_path", tm_src)
            self.assertIn("CANONICAL_PST2_CODE_WIDTH", tm_src)
            adv_src = (REPO_ROOT / "histocc" / "adversarial_occupations.py").read_text(encoding="utf-8")
            self.assertIn("validate_repo_data_path", adv_src)
            self.assertNotIn('data_path = "Data/Training_data"', adv_src)

    def test_global_batch_multi_target_quota_auditor_and_baseline_gated_promotion(self):
        from histocc.evaluation_runner import (
            MultiTargetCollapseGateConfig,
            evaluate_checkpoint_promotion,
        )
        from histocc.samplers import MultiTargetQuotaError
        from histocc.seq2seq_mixer_engine import GlobalBatchMultiTargetQuotaAuditor

        # 1. GlobalBatchMultiTargetQuotaAuditor passes >= 0.90 and blocks < 0.90 (incl. negative dilution!)
        auditor = GlobalBatchMultiTargetQuotaAuditor(min_quota=0.90, enforce=True)
        auditor.record_microbatch(np.array([2, 2, 2, 2, 2, 2, 2, 2, 2, 1]), occupational_loss_mask=np.ones(10, dtype=bool))
        step1 = auditor.verify_optimizer_step(global_step=1, phase="base")
        self.assertTrue(step1["quota_met"])
        self.assertAlmostEqual(step1["global_share"], 0.90)

        # Negative dilution: 9 rows have gold_num_codes=2, 1 has mask=False -> 8/10 = 0.80 < 0.90 -> FAILS!
        auditor.record_microbatch(
            np.array([2, 2, 2, 2, 2, 2, 2, 2, 2, 1]),
            occupational_loss_mask=np.array([True] * 8 + [False, True]),
        )
        with self.assertRaises(MultiTargetQuotaError):
            auditor.verify_optimizer_step(global_step=2, phase="base")

        # 2. Multi-occupation measured-baseline checkpoint promotion gate: PASS vs BLOCK cases!
        baseline = {
            "free_decoding_exact_set_match_end_to_end": 0.70,
            "free_decoding_multi_target_exact_set_accuracy": 0.45,
            "free_decoding_multi_target_recall": 0.62,
            "free_decoding_multi_target_f1": 0.60,
            "free_decoding_multiple_detection_recall": 0.68,
            "free_decoding_single_target_exact_set_accuracy": 0.78,
            "free_decoding_false_multiple_rate_on_singles": 0.05,
            "free_decoding_predicted_multi_share": 0.14,
        }
        gate = MultiTargetCollapseGateConfig(
            baseline_metrics=baseline,
            require_measured_baseline=True,
        )

        # BLOCK case A: Higher overall exact match (0.78 > 0.70), but regresses on multi-occ exact & F1!
        regressed_cand = {
            "free_decoding_exact_set_match_end_to_end": 0.78,
            "free_decoding_multi_target_exact_set_accuracy": 0.35,  # < 0.45 baseline!
            "free_decoding_multi_target_recall": 0.63,
            "free_decoding_multi_target_f1": 0.55,  # < 0.60 baseline!
            "free_decoding_multiple_detection_recall": 0.68,
            "free_decoding_single_target_exact_set_accuracy": 0.84,
            "free_decoding_false_multiple_rate_on_singles": 0.04,
            "free_decoding_predicted_multi_share": 0.12,
        }
        dec_block = evaluate_checkpoint_promotion(
            regressed_cand,
            previous_best_score=0.70,
            collapse_gate=gate,
        )
        self.assertFalse(dec_block.promoted)
        self.assertTrue(any("regression_vs_baseline:multi_target_exact_set_accuracy" in r for r in dec_block.reasons))
        self.assertTrue(any("regression_vs_baseline:multi_target_f1" in r for r in dec_block.reasons))

        # BLOCK case B: Missing measured baseline when require_measured_baseline=True -> BLOCKED!
        gate_no_base = MultiTargetCollapseGateConfig(require_measured_baseline=True)
        dec_no_base = evaluate_checkpoint_promotion(
            baseline,
            previous_best_score=None,
            collapse_gate=gate_no_base,
        )
        self.assertFalse(dec_no_base.promoted)
        self.assertIn("missing_measured_baseline", dec_no_base.reasons)

        # PASS case: Beats or preserves measured baseline on ALL multi-occ metrics AND improves overall!
        improved_cand = {
            "free_decoding_exact_set_match_end_to_end": 0.76,
            "free_decoding_multi_target_exact_set_accuracy": 0.52,
            "free_decoding_multi_target_recall": 0.68,
            "free_decoding_multi_target_f1": 0.66,
            "free_decoding_multiple_detection_recall": 0.72,
            "free_decoding_single_target_exact_set_accuracy": 0.80,
            "free_decoding_false_multiple_rate_on_singles": 0.05,
            "free_decoding_predicted_multi_share": 0.16,
        }
        dec_pass = evaluate_checkpoint_promotion(
            improved_cand,
            previous_best_score=0.70,
            collapse_gate=gate,
        )
        self.assertTrue(dec_pass.promoted)
        self.assertAlmostEqual(dec_pass.candidate_score, 0.76)
        self.assertTrue(dec_pass.gate_result.observed["baseline_checked"])
        self.assertGreater(dec_pass.gate_result.observed["baseline_deltas"]["multi_target_exact_set_accuracy"], 0.0)

    def test_preserve_model_training_mode_and_grad_share_normalization(self):
        model = _MockModel()
        self.assertTrue(model.training)
        with self.assertRaises(RuntimeError):
            with preserve_model_training_mode(model):
                self.assertFalse(model.training)
                raise RuntimeError("probe boom")
        # Training mode MUST be restored even after an exception!
        self.assertTrue(model.training)

        shares = normalize_grad_contribution_shares({"seq2seq": 3.0, "flat": 1.0, "count": 0.0})
        self.assertAlmostEqual(shares["seq2seq"], 0.75)
        self.assertAlmostEqual(shares["flat"], 0.25)
        self.assertAlmostEqual(shares["count"], 0.0)
        self.assertAlmostEqual(sum(shares.values()), 1.0)
        self.assertEqual(normalize_grad_contribution_shares({"seq2seq": 0.0, "flat": 0.0}), {"seq2seq": 0.0, "flat": 0.0})

    def test_baseline_gating_fresh_scratch_encoder_only_full_ckpt_and_resume(self):
        from histocc.evaluation_runner import (
            MultiTargetCollapseGateConfig,
            evaluate_checkpoint_promotion,
        )
        from histocc.seq2seq_mixer_engine import resolve_baseline_collapse_gate

        healthy_cand = {
            "free_decoding_exact_set_match_end_to_end": 0.72,
            "free_decoding_multi_target_exact_set_accuracy": 0.42,
            "free_decoding_multi_target_recall": 0.60,
            "free_decoding_multi_target_f1": 0.58,
            "free_decoding_multiple_detection_recall": 0.65,
            "free_decoding_single_target_exact_set_accuracy": 0.78,
            "free_decoding_false_multiple_rate_on_singles": 0.05,
            "free_decoding_predicted_multi_share": 0.14,
        }
        collapsed_cand = {
            "free_decoding_exact_set_match_end_to_end": 0.80,
            "free_decoding_multi_target_exact_set_accuracy": 0.01,  # collapsed!
            "free_decoding_multi_target_recall": 0.05,
            "free_decoding_multi_target_f1": 0.04,
            "free_decoding_multiple_detection_recall": 0.05,
            "free_decoding_single_target_exact_set_accuracy": 0.90,
            "free_decoding_false_multiple_rate_on_singles": 0.01,
            "free_decoding_predicted_multi_share": 0.002,
        }
        strong_baseline = {
            "step": 0,
            "free_decoding_exact_set_match_end_to_end": 0.70,
            "free_decoding_multi_target_exact_set_accuracy": 0.50,
            "free_decoding_multi_target_recall": 0.65,
            "free_decoding_multi_target_f1": 0.62,
            "free_decoding_multiple_detection_recall": 0.70,
            "free_decoding_single_target_exact_set_accuracy": 0.78,
            "free_decoding_false_multiple_rate_on_singles": 0.05,
            "free_decoding_predicted_multi_share": 0.15,
        }
        improved_over_baseline = {
            **strong_baseline,
            "free_decoding_exact_set_match_end_to_end": 0.77,
            "free_decoding_multi_target_exact_set_accuracy": 0.55,
            "free_decoding_multi_target_recall": 0.70,
            "free_decoding_multi_target_f1": 0.68,
            "free_decoding_multiple_detection_recall": 0.74,
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Fresh from scratch / encoder-only warm start: MUST NOT run step-0 random baseline,
            #    MUST keep static minimum multi-occupation collapse gate active, and persist provenance on resume!
            for init_kind in ("scratch", "encoder_only"):
                run_dir = tmp_path / f"run_{init_kind}"
                run_dir.mkdir()
                step0_calls = 0

                def _fail_if_called():
                    nonlocal step0_calls
                    step0_calls += 1
                    return {"step": 0, "free_decoding_multi_target_exact_set_accuracy": 0.0}

                gate, prov = resolve_baseline_collapse_gate(
                    MultiTargetCollapseGateConfig(require_measured_baseline=False),
                    save_dir=run_dir,
                    current_step=0,
                    measure_baseline_before_train=True,  # even if caller passes True, random decoder is skipped!
                    decoder_is_random_init=True,
                    init_kind=init_kind,
                    measure_baseline_fn=_fail_if_called,
                    input_profile="pst2_v2",
                )
                self.assertEqual(step0_calls, 0)
                self.assertIsNotNone(gate)
                assert gate is not None
                self.assertIsNone(gate.baseline_metrics)
                self.assertFalse(gate.require_measured_baseline)
                self.assertEqual(prov["mode"], "static_floor_only")
                self.assertTrue(prov["decoder_is_random_init"])
                self.assertTrue(prov["skipped_random_step0_baseline"])
                self.assertFalse((run_dir / "baseline_val_metrics.json").exists())

                # Collapsed candidate BLOCKED by static minimum multi-occ gate; healthy candidate PROMOTED!
                self.assertFalse(evaluate_checkpoint_promotion(collapsed_cand, collapse_gate=gate).promoted)
                self.assertTrue(evaluate_checkpoint_promotion(healthy_cand, collapse_gate=gate).promoted)

                # Save provenance in checkpoint state and resume at step 500 without explicit baseline path.
                ckpt = build_training_checkpoint_state(
                    model=_MockModel(),
                    optimizer=_MockOptimizer(_MockModel()),
                    scheduler=_MockScheduler(),
                    current_step=500,
                    baseline_provenance=prov,
                )
                restored = restore_training_checkpoint_state(ckpt)
                self.assertEqual(restored["baseline_provenance"]["mode"], "static_floor_only")

                resumed_gate, resumed_prov = resolve_baseline_collapse_gate(
                    MultiTargetCollapseGateConfig(require_measured_baseline=False),
                    save_dir=run_dir,
                    current_step=500,
                    resume_checkpoint_state=ckpt,
                    input_profile="pst2_v2",
                )
                self.assertIsNotNone(resumed_gate)
                assert resumed_gate is not None
                self.assertIsNone(resumed_gate.baseline_metrics)
                self.assertFalse(resumed_gate.require_measured_baseline)
                self.assertEqual(resumed_prov["mode"], "static_floor_only")
                self.assertFalse(evaluate_checkpoint_promotion(collapsed_cand, collapse_gate=resumed_gate).promoted)
                self.assertTrue(evaluate_checkpoint_promotion(healthy_cand, collapse_gate=resumed_gate).promoted)

            # 2. Fresh full-checkpoint warm start: measures step-0 baseline, persists baseline_val_metrics.json,
            #    and reloads it automatically on resume when current_step > 0 with no explicit baseline path!
            full_dir = tmp_path / "run_full_ckpt"
            full_dir.mkdir()
            eval_calls = 0

            def _measure_full():
                nonlocal eval_calls
                eval_calls += 1
                return dict(strong_baseline)

            full_gate, full_prov = resolve_baseline_collapse_gate(
                MultiTargetCollapseGateConfig(require_measured_baseline=True),
                save_dir=full_dir,
                current_step=0,
                measure_baseline_before_train=True,
                decoder_is_random_init=False,
                init_kind="full_checkpoint",
                measure_baseline_fn=_measure_full,
                input_profile="pst2_v2",
            )
            self.assertEqual(eval_calls, 1)
            self.assertEqual(full_prov["mode"], "measured_full_checkpoint")
            self.assertTrue((full_dir / "baseline_val_metrics.json").is_file())
            self.assertIsNotNone(full_gate)
            assert full_gate is not None
            # healthy_cand regresses vs strong_baseline (0.42 < 0.50) -> BLOCKED!
            self.assertFalse(evaluate_checkpoint_promotion(healthy_cand, collapse_gate=full_gate).promoted)
            self.assertTrue(evaluate_checkpoint_promotion(improved_over_baseline, collapse_gate=full_gate).promoted)

            full_ckpt = build_training_checkpoint_state(
                model=_MockModel(),
                optimizer=_MockOptimizer(_MockModel()),
                scheduler=_MockScheduler(),
                current_step=1000,
                baseline_provenance=full_prov,
            )

            # Resume at step 1000 WITHOUT explicit baseline_metrics -> reloads persisted baseline_val_metrics.json!
            reloaded_gate, reloaded_prov = resolve_baseline_collapse_gate(
                MultiTargetCollapseGateConfig(require_measured_baseline=False),
                save_dir=full_dir,
                current_step=1000,
                resume_checkpoint_state=full_ckpt,
                input_profile="pst2_v2",
            )
            self.assertEqual(reloaded_prov["mode"], "reloaded_persisted")
            self.assertIsNotNone(reloaded_gate)
            assert reloaded_gate is not None
            self.assertIsNotNone(reloaded_gate.baseline_metrics)
            self.assertTrue(reloaded_gate.require_measured_baseline)
            # Regressed candidate still BLOCKED after resume; improved candidate PROMOTED!
            dec_reg = evaluate_checkpoint_promotion(healthy_cand, collapse_gate=reloaded_gate)
            self.assertFalse(dec_reg.promoted)
            self.assertTrue(any("regression_vs_baseline" in r for r in dec_reg.reasons))
            self.assertTrue(evaluate_checkpoint_promotion(improved_over_baseline, collapse_gate=reloaded_gate).promoted)

            # Resume without checkpoint provenance still reloads baseline_val_metrics.json from save_dir!
            legacy_resume_gate, legacy_resume_prov = resolve_baseline_collapse_gate(
                MultiTargetCollapseGateConfig(require_measured_baseline=True),
                save_dir=full_dir,
                current_step=1000,
                resume_checkpoint_state={"step": 1000},
                input_profile="pst2_v2",
            )
            self.assertEqual(legacy_resume_prov["mode"], "reloaded_persisted")
            self.assertFalse(evaluate_checkpoint_promotion(healthy_cand, collapse_gate=legacy_resume_gate).promoted)
            self.assertTrue(evaluate_checkpoint_promotion(improved_over_baseline, collapse_gate=legacy_resume_gate).promoted)

            # Tampered baseline_val_metrics.json detected via checkpoint provenance metrics_sha256!
            persisted_file = full_dir / "baseline_val_metrics.json"
            tampered_payload = json.loads(persisted_file.read_text(encoding="utf-8"))
            tampered_payload["free_decoding_multi_target_exact_set_accuracy"] = 0.01
            persisted_file.write_text(json.dumps(tampered_payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                resolve_baseline_collapse_gate(
                    MultiTargetCollapseGateConfig(require_measured_baseline=True),
                    save_dir=full_dir,
                    current_step=1000,
                    resume_checkpoint_state=full_ckpt,
                    input_profile="pst2_v2",
                )

            # Missing persisted baseline_val_metrics.json when checkpoint required baseline fails closed!
            persisted_file.unlink()
            missing_gate, missing_prov = resolve_baseline_collapse_gate(
                MultiTargetCollapseGateConfig(require_measured_baseline=False),
                save_dir=full_dir,
                current_step=1000,
                resume_checkpoint_state=full_ckpt,
                input_profile="pst2_v2",
            )
            self.assertTrue(missing_prov.get("missing_persisted_baseline"))
            dec_missing = evaluate_checkpoint_promotion(improved_over_baseline, collapse_gate=missing_gate)
            self.assertFalse(dec_missing.promoted)
            self.assertIn("missing_measured_baseline", dec_missing.reasons)

            # 3. Explicit --baseline-metrics-json on encoder-only warm start persists & reloads cleanly!
            exp_dir = tmp_path / "run_explicit_enc"
            exp_dir.mkdir()
            exp_gate, exp_prov = resolve_baseline_collapse_gate(
                MultiTargetCollapseGateConfig(require_measured_baseline=True),
                baseline_metrics=strong_baseline,
                baseline_metrics_path="/external/prev_baseline.json",
                save_dir=exp_dir,
                current_step=0,
                decoder_is_random_init=True,
                init_kind="encoder_only",
                input_profile="pst2_v2",
            )
            self.assertEqual(exp_prov["mode"], "explicit_json")
            self.assertTrue((exp_dir / "baseline_val_metrics.json").is_file())
            exp_ckpt = build_training_checkpoint_state(
                model=_MockModel(),
                optimizer=_MockOptimizer(_MockModel()),
                scheduler=_MockScheduler(),
                current_step=250,
                baseline_provenance=exp_prov,
            )
            exp_resumed_gate, exp_resumed_prov = resolve_baseline_collapse_gate(
                MultiTargetCollapseGateConfig(require_measured_baseline=False),
                save_dir=exp_dir,
                current_step=250,
                resume_checkpoint_state=exp_ckpt,
                input_profile="pst2_v2",
            )
            self.assertEqual(exp_resumed_prov["mode"], "reloaded_persisted")
            self.assertFalse(evaluate_checkpoint_promotion(healthy_cand, collapse_gate=exp_resumed_gate).promoted)
            self.assertTrue(evaluate_checkpoint_promotion(improved_over_baseline, collapse_gate=exp_resumed_gate).promoted)

    def test_provenance_assembly_manifest_shapes_strict_sha_and_exclusions(self):
        from histocc.provenance import (
            ProvenanceError,
            extract_allowlist_entries,
            validate_repo_data_path,
        )
        from histocc.pst2_lookup import compute_file_sha256

        with tempfile.TemporaryDirectory() as tmp:
            repo_root = Path(tmp) / "pst2-training-pipeline"
            preview_dir = repo_root / "out" / "_preview"
            splits_dir = preview_dir / "splits"
            core_dir = repo_root / "core"
            trans_dir = repo_root / "translations"
            for d in (preview_dir, splits_dir, core_dir, trans_dir):
                d.mkdir(parents=True)

            # Create real files inside the temporary repo root.
            final_csv = preview_dir / "final_training_data.csv"
            scheme_csv = preview_dir / "pst2_scheme.csv"
            lookup_json = repo_root / "PST2_Code_Lookup.json"
            scheme_lookup_json = preview_dir / "pst2_lookup_snapshot.json"
            train_split_csv = splits_dir / "train.csv"
            val_split_csv = splits_dir / "val.csv"
            core_csv = core_dir / "EN_CENSUS.csv"
            trans_csv = trans_dir / "DE_TRANS.csv"
            excluded_csv = core_dir / "EXCLUDED_SOURCE.csv"
            unlisted_csv = preview_dir / "unlisted_rogue.csv"

            final_csv.write_text("RowID,lang,occ1,pst2_1\nr1,en,farmer,1,1,0,0,0,0,0,0\n", encoding="utf-8")
            scheme_csv.write_text("label\n1,1,0,0,0,0,0,0,0\n", encoding="utf-8")
            lookup_json.write_text('{"11111111-1111-4111-8111-111111111111":{"code":"1,1,0,0,0,0,0,0","name":"farmer"}}', encoding="utf-8")
            scheme_lookup_json.write_text('{"snapshot":true}', encoding="utf-8")
            train_split_csv.write_text("RowID\nr1\n", encoding="utf-8")
            val_split_csv.write_text("RowID\nr2\n", encoding="utf-8")
            core_csv.write_text("title\nfarmer\n", encoding="utf-8")
            trans_csv.write_text("title\nBauer\n", encoding="utf-8")
            excluded_csv.write_text("title\nbad\n", encoding="utf-8")
            unlisted_csv.write_text("title\nrogue\n", encoding="utf-8")

            # Realistic assembly manifest combining singular output.file, schemeArtifacts.files.schemeCsv
            # + matching hashes, splitFiles, SHA-string inputs map, pst2 lookup, and excludedFiles!
            manifest_path = preview_dir / "manifest.json"
            manifest_payload = {
                "output": {
                    "file": "out/_preview/final_training_data.csv",
                    "sha256": compute_file_sha256(final_csv),
                },
                "schemeArtifacts": {
                    # Distinct top-level lookupSha256 MUST NOT bleed onto schemeCsv!
                    "lookupSha256": compute_file_sha256(lookup_json),
                    "files": {
                        "schemeCsv": "out/_preview/pst2_scheme.csv",
                        "lookupJson": "pst2_lookup_snapshot.json",  # manifest-relative!
                    },
                    "hashes": {
                        "schemeCsv": compute_file_sha256(scheme_csv),
                        "lookupJson": compute_file_sha256(scheme_lookup_json),
                    },
                },
                "splitFiles": {
                    "train": "out/_preview/splits/train.csv",
                    "val": {
                        "file": "splits/val.csv",  # manifest-relative!
                        "sha256": compute_file_sha256(val_split_csv),
                    },
                },
                "splitFileHashes": {
                    "train": compute_file_sha256(train_split_csv),
                },
                "inputs": {
                    "core/EN_CENSUS.csv": compute_file_sha256(core_csv),
                    "translations/DE_TRANS.csv": compute_file_sha256(trans_csv),
                    "core/EXCLUDED_SOURCE.csv": compute_file_sha256(excluded_csv),
                },
                "excludedFiles": ["core/EXCLUDED_SOURCE.csv"],
                "pst2": {
                    "lookupFile": "PST2_Code_Lookup.json",
                    "lookupSha256": compute_file_sha256(lookup_json),
                },
            }
            manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

            # Every allowlisted artifact passes strict repo + manifest + SHA-256 verification!
            for target_p, role in (
                (final_csv, "dataset"),
                (scheme_csv, "scheme_csv"),
                (scheme_lookup_json, "pst2_lookup"),
                (lookup_json, "pst2_lookup"),
                (train_split_csv, "dataset"),
                (val_split_csv, "dataset"),
                (core_csv, "dataset"),
                (trans_csv, "dataset"),
            ):
                resolved = validate_repo_data_path(
                    target_p,
                    allowed_data_root=repo_root,
                    role=role,
                    allowlist_manifest=manifest_path,
                    must_exist=True,
                )
                self.assertEqual(resolved, target_p.resolve())

            # Unlisted path MUST be rejected!
            with self.assertRaises(ProvenanceError):
                validate_repo_data_path(
                    unlisted_csv,
                    allowed_data_root=repo_root,
                    role="dataset",
                    allowlist_manifest=manifest_path,
                )

            # Excluded path MUST be rejected even though it also appeared in inputs!
            with self.assertRaises(ProvenanceError):
                validate_repo_data_path(
                    excluded_csv,
                    allowed_data_root=repo_root,
                    role="dataset",
                    allowlist_manifest=manifest_path,
                )

            # Top-level lookup shapes also validate cleanly!
            top_lookup_manifest = {
                "lookupFile": "PST2_Code_Lookup.json",
                "lookupSha256": compute_file_sha256(lookup_json),
                "output": {"file": "out/_preview/final_training_data.csv", "fileSha256": compute_file_sha256(final_csv)},
            }
            validate_repo_data_path(
                lookup_json,
                allowed_data_root=repo_root,
                role="pst2_lookup",
                allowlist_manifest=top_lookup_manifest,
            )

            # Conflicting SHAs for the same path in one manifest MUST raise ProvenanceError!
            conflicting_manifest = {
                "pst2": {"lookupFile": "PST2_Code_Lookup.json", "lookupSha256": "a" * 64},
                "lookupFile": "PST2_Code_Lookup.json",
                "lookupSha256": "b" * 64,
            }
            with self.assertRaises(ProvenanceError):
                extract_allowlist_entries(conflicting_manifest, resolved_root=repo_root)

            # Path traversal inside manifest MUST NOT be registered!
            escape_manifest = {
                "output": {"file": "../../../etc/passwd", "sha256": "c" * 64},
            }
            self.assertEqual(
                extract_allowlist_entries(escape_manifest, resolved_root=repo_root, manifest_dir=preview_dir),
                {},
            )

            # Tampering 1 byte of scheme_csv MUST fail strict SHA-256 verification!
            scheme_csv.write_text("label\n1,1,0,0,0,0,0,0,0\nTAMPERED\n", encoding="utf-8")
            with self.assertRaises(ProvenanceError):
                validate_repo_data_path(
                    scheme_csv,
                    allowed_data_root=repo_root,
                    role="scheme_csv",
                    allowlist_manifest=manifest_path,
                )

    def test_augmentation_guard_maps_wired_from_cache_and_block_leakage(self):
        from histocc.augmentation import (
            AugmentationGuardError,
            AugmentationPolicy,
            AugmentationRecord,
            ControlledAugmenter,
            OP_OCR_HANDWRITING,
        )
        from histocc.input_profiles import make_grouping_key
        from histocc.target_prep import (
            DEFAULT_HELDOUT_KEYS_FILENAME,
            load_augmentation_guard_maps_from_cache,
            prepare_and_write_finetuning_data,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            allowed_repo = tmp_root / "pst2-training-pipeline"
            allowed_repo.mkdir()
            lookup_path = allowed_repo / "PST2_Code_Lookup.json"
            lookup_entries = [
                {"id": "00000000-0000-0000-0000-000000000001", "code": "1,1,0,0,0,0,0,0", "name": "farmer"},
                {"id": "00000000-0000-0000-0000-000000000002", "code": "2,1,0,0,0,0,0,0", "name": "clerk"},
                {"id": "00000000-0000-0000-0000-000000000003", "code": "3,1,0,0,0,0,0,0", "name": "other"},
            ]
            lookup_path.write_text(json.dumps(lookup_entries), encoding="utf-8")
            lookup = PST2Lookup.from_json_file(lookup_path)
            fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)

            # Dataset with train + val + cal + test:
            # - OCR of 'farmer' ('rn' <-> 'm') produces 'farrner' which is in CAL holdout!
            # - OCR of 'clerk' ('cl' <-> 'd') produces 'derk' which is a conflicting TRAINING title!
            dataset_csv = allowed_repo / "dataset.csv"
            dataset_csv.write_text(
                "RowID,lang,occ1,pst2_1,pst2_2,pst2_3,pst2_4,pst2_5,split,family_id\n"
                't1,en,farmer,"1,1,0,0,0,0,0,0",,,,,train,f_t1\n'
                't2,en,clerk,"2,1,0,0,0,0,0,0",,,,,train,f_t2\n'
                't3,en,derk,"3,1,0,0,0,0,0,0",,,,,train,f_t3\n'
                'v1,en,tailor,"1,1,0,0,0,0,0,0",,,,,val,f_v1\n'
                'c1,en,farrner,"2,1,0,0,0,0,0,0",,,,,cal,f_c1\n'
                'te1,en,farner,"3,1,0,0,0,0,0,0",,,,,test,f_te1\n',
                encoding="utf-8",
            )
            cache_dir = tmp_root / "cache_out"
            art = prepare_and_write_finetuning_data(
                dataset_csv,
                save_path=cache_dir,
                profile="pst2_v2",
                lookup=lookup,
                formatter=fmt,
                allowed_data_root=allowed_repo,
                require_explicit_splits=True,
            )
            heldout_file = cache_dir / DEFAULT_HELDOUT_KEYS_FILENAME
            self.assertTrue(heldout_file.is_file())
            self.assertEqual(art.heldout_grouping_keys_path, heldout_file)

            # Held-out cache artifact MUST contain ONLY text keys (val/cal/test) and ZERO labels/UUIDs!
            raw_json_text = heldout_file.read_text(encoding="utf-8")
            self.assertNotIn("00000000-0000-0000-0000-000000000001", raw_json_text)
            self.assertNotIn("1,1,0,0,0,0,0,0", raw_json_text)
            parsed_ho = json.loads(raw_json_text)
            self.assertEqual(parsed_ho["splits_included"], ["cal", "test", "val"])

            ho_keys, known_titles = load_augmentation_guard_maps_from_cache(cache_dir)
            self.assertIn(make_grouping_key("tailor", "en"), ho_keys)
            self.assertIn(make_grouping_key("farrner", "en"), ho_keys)
            self.assertIn(make_grouping_key("farner", "en"), ho_keys)
            # Held-out titles MUST NOT appear in training-only known_title_targets!
            self.assertNotIn(make_grouping_key("tailor", "en"), known_titles)
            self.assertIn(make_grouping_key("derk", "en"), known_titles)

            # Wire active controlled_pilot from prepared cache -> succeeds and enforces BOTH guards!
            pilot_args = finetune.parse_args(
                ["--input-profile", "pst2_v2", "--augmentation-mode", "controlled_pilot"]
            )
            aug = finetune.build_controlled_augmenter_from_args(
                pilot_args,
                is_training_split=True,
                prepared_cache_dir=cache_dir,
            )
            self.assertIsNotNone(aug)
            assert aug is not None
            # Restrict OCR to character confusions (no word break/fuse) to test exact collision rejection.
            aug_strict = ControlledAugmenter(
                AugmentationPolicy.default_pilot(run_seed=4, allow_ocr_word_break_fuse=False),
                heldout_grouping_keys=ho_keys,
                known_title_targets=known_titles,
                require_leakage_guards=True,
            )
            res_ho = aug_strict.augment(
                AugmentationRecord("t1", "farmer", "en", ("1,1,0,0,0,0,0,0,0",)),
                force_operator=OP_OCR_HANDWRITING,
            )
            self.assertFalse(res_ho.modified)
            self.assertEqual(res_ho.skipped_reason, "heldout_key_collision")

            res_conf = aug_strict.augment(
                AugmentationRecord("t2", "clerk", "en", ("2,1,0,0,0,0,0,0,0",)),
                force_operator=OP_OCR_HANDWRITING,
            )
            self.assertFalse(res_conf.modified)
            self.assertEqual(res_conf.skipped_reason, "conflicting_known_title")

            # Removing heldout_grouping_keys.json from cache causes active pilot to fail closed!
            heldout_file.unlink()
            with self.assertRaises(AugmentationGuardError):
                finetune.build_controlled_augmenter_from_args(
                    pilot_args,
                    is_training_split=True,
                    prepared_cache_dir=cache_dir,
                )


# ===========================================================================
# 6. Optional PyTorch Tests (skipped cleanly when torch is not installed)
# ===========================================================================


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for tensor/autograd tests")
class TestPackageETorchComponents(unittest.TestCase):
    def test_sharded_eval_and_report(self):
        """Also runnable under torchrun with three CPU/Gloo ranks and no network model."""
        from datetime import timedelta
        from histocc.evaluation_runner import select_frozen_validation_panel
        from histocc.seq2seq_mixer_engine import evaluate
        from histocc.training_report import record_validation

        class Rows(list):
            formatter = construct_pst2_v2_formatter()
            map_code_label = {"1,0,0,0,0,0,0,0,0": 0}

        class Model(nn.Module):
            def forward(self, input_ids, target, **kwargs):
                # Partial teacher-forced block must never enter strict PST2 parsing.
                digit = Rows.formatter.map_char_idx["1"]
                logits = torch.zeros(*target.shape, digit + 1)
                logits[:, :8, digit] = 1
                logits[:, 8:, PAD_IDX] = 1
                return logits, torch.ones(len(input_ids), 1)

        class Loss:
            def __call__(self, *args, **kwargs):
                return torch.tensor(0.)

            loss_fn_linear = loss_fn_seq2seq = __call__

        def decode(batch):
            self.assertFalse({"gold_num_codes", "true_codes", "targets_linear"} & batch.keys())
            return dict(codes=[["1,0,0,0,0,0,0,0,0"] for _ in batch["record_id"]])

        def collate(items):
            batch = torch.utils.data.default_collate(items)
            batch["true_codes"] = [("1,0,0,0,0,0,0,0,0",) for _ in items]
            return batch

        dataset = [dict(record_id=str(i), lang="en", disposition="valid", raw_text="farmer",
                        input_ids=torch.ones(3, dtype=torch.long), attention_mask=torch.ones(3),
                        gold_num_codes=1, targets_linear=torch.ones(1),
                        targets_seq2seq=torch.tensor([BOS_IDX] + [5] * 9 + [PAD_IDX] * 36 + [EOS_IDX]))
                   for i in range(11)]
        dataset = Rows(dataset)
        model = Model()
        dist = torch.distributed
        distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
        if distributed:
            dist.init_process_group("gloo", timeout=timedelta(seconds=60))
            self.addCleanup(dist.destroy_process_group)
        shard = torch.utils.data.DistributedSampler(dataset, shuffle=False) if distributed else None
        loader = torch.utils.data.DataLoader(dataset, batch_size=3, sampler=shard, collate_fn=collate)
        with tempfile.TemporaryDirectory() as folder:
            for step, size in enumerate([7, 2, 11], 1):
                panel = (select_frozen_validation_panel(dataset, panel_size=size, seed=42)
                         if size < len(dataset) else None)
                result = evaluate(model, loader, Loss(), torch.device("cpu"), run_probe=False,
                                  free_decoder=decode, eval_free_decoding=True, panel=panel,
                                  sync_distributed=distributed, known_languages=["en", "cy"],
                                  is_full_validation=panel is None, return_full_dict=True)
                report = result["free_decode_report"]
                self.assertTrue(model.training)
                self.assertEqual(report.metrics["overall"]["support"], size)
                self.assertEqual(report.metrics["overall"]["exact_set_match_end_to_end"], 1., report.metrics["overall"])
                self.assertEqual(result["lang_metrics"]["flat_support_en"], size)
                self.assertEqual(result["flat_acc"], 100.)
                record_validation(folder, step, 2 * step, report, result["lang_metrics"],
                                  "fixture", dict(grad_accum_steps=2), .001, None, .1, False)
            html = (Path(folder) / "progress.html").read_text(encoding="utf-8")
            self.assertIn("Full validation", html)
            self.assertIn("Panel validation", html)

    def test_replay_first_eval_before_next_batch_and_flush_partial_window(self):
        from unittest.mock import patch
        from histocc.quota_schedule import Curriculum
        from histocc.samplers import SamplerRecordMeta
        from histocc.seq2seq_mixer_engine import train_one_epoch

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(1.))

            def forward(self, input_ids, target, **kwargs):
                return self.weight.expand(*target.shape, 16), self.weight.expand(len(target), 1)

        model = Tiny()
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        meta = [SamplerRecordMeta(index=i, lang="en", source_family=str(i),
                                  distinct_code_count=2, source_dataset="src") for i in range(12)]
        cfg = JointSamplerConfig.for_pst2_v2(batch_size=2, total_draws=6, seed=1)
        sampler = JointStratifiedBatchSampler(meta, config=cfg)
        sampler.set_quota_stage(0)
        rows = [dict(input_ids=torch.ones(3, dtype=torch.long), attention_mask=torch.ones(3),
                     gold_num_codes=2, targets_linear=torch.ones(1),
                     targets_seq2seq=torch.tensor([BOS_IDX] + [5] * 18 + [PAD_IDX] * 27 + [EOS_IDX]))
                for _ in meta]
        loader = torch.utils.data.DataLoader(rows, batch_sampler=sampler)
        phase = dict(phase_name="base", start_step=0, grad_accum_steps=2, per_gpu_batch_size=2,
                     world_size=1, optimizer_steps_per_epoch=2, lr_multiplier=1.)
        state = dict(curriculum=Curriculum({}, next_eval=1), grad_accum_steps=2, active_phase_index=0,
                     pending_switch=False, training_schedule=[phase])
        with tempfile.TemporaryDirectory() as folder:
            args = dict(model=model, optimizer=optimizer, scheduler=scheduler,
                        loss_fn=lambda **kw: kw["out_linear"].mean(), device=torch.device("cpu"),
                        train_sampler=sampler, data_loader=loader, data_loader_eval=loader,
                        eval_interval=1, full_val_interval=2, frozen_val_panel=object(), save_dir=folder,
                        eval_free_decoding=True, late_phase_state=state, total_steps=2,
                        enforce_min_multi_target_quota=True)
            target = "histocc.seq2seq_mixer_engine.evaluate"
            with patch(target, side_effect=RuntimeError("interrupted")), self.assertRaisesRegex(RuntimeError, "interrupted"):
                train_one_epoch(current_step=0, **args)
            saved = torch.load(Path(folder) / "last.bin", weights_only=False)
            self.assertEqual(saved["sampler_state"]["cursor"], 2)
            sampler.load_state_dict(saved["sampler_state"])
            controller = Curriculum.restore({}, saved["active_schedule_state"]["curriculum"])
            self.assertEqual(controller.pending_eval, 1)
            state["curriculum"] = controller
            calls = []

            def evaluation(**kw):
                calls.append((kw["is_full_validation"], int(optimizer.state[model.weight]["step"])))
                report = types.SimpleNamespace(is_full_validation=kw["is_full_validation"],
                                               metrics=TestStagedQuota.report())
                return dict(val_loss=0., val_loss_linear=0., val_loss_seq2seq=0.,
                            seq_acc=0., token_acc=0., flat_acc=0., free_decode_report=report)

            with patch(target, side_effect=evaluation), patch("histocc.seq2seq_mixer_engine.record_validation"):
                end = train_one_epoch(current_step=1, current_micro_step=2, **args)
            self.assertEqual(calls, [(False, 1), (True, 2)])
            self.assertEqual(end, (2, 3))
            self.assertEqual(controller.last_full, 2)
            self.assertEqual(controller.draws, 6)

    def test_canonical_sequence_loss_and_pst2_mixer_loss_all_edge_cases(self):
        from histocc.loss.order_invariant import BlockOrderInvariantLoss, CanonicalPST2SequenceLoss
        from histocc.loss.mixer import PST2MixerLoss, measure_encoder_grad_contributions

        fmt = construct_pst2_v2_formatter(slot_capacity=5, block_size=9)
        lookup = _build_synthetic_pst2_lookup()
        c = [r.machine_code for r in lookup.records]
        vocab_size = max(fmt.num_classes) + 1

        seq_loss_fn = CanonicalPST2SequenceLoss(pad_idx=PAD_IDX, nb_blocks=5, block_size=9, stop_loss_weight=1.0)
        mixer_loss_fn = PST2MixerLoss(
            loss_fn_seq2seq=seq_loss_fn,
            seq2seq_weight=0.2,
            count_loss_weight=0.1,
            abstention_loss_weight=0.1,
            nb_blocks=5,
            block_size=9,
            pad_idx=PAD_IDX,
        )

        # Case 1: mixed batch covering 0, 1, 2, 5 codes
        tb = build_canonical_pst2_targets_and_masks(
            code_sets=[[], [c[0]], [c[0], c[1]], [c[0], c[1], c[2], c[3], c[4]]],
            formatter=fmt,
            lookup=lookup,
        )
        yhat = torch.randn(4, 46, vocab_size, requires_grad=True)
        out_lin = torch.randn(4, 6, requires_grad=True)
        count_logits = torch.randn(4, 6, requires_grad=True)
        abs_logits = torch.randn(4, requires_grad=True)
        target_seq = torch.from_numpy(tb.target_seq)
        target_lin = torch.zeros(4, 6)
        target_lin[1, 0] = 1.0
        target_lin[2, :2] = 1.0
        target_lin[3, :5] = 1.0
        counts = torch.from_numpy(tb.distinct_counts)
        occ_mask = torch.from_numpy(tb.occupational_loss_mask)
        abs_target = torch.tensor([1, 0, -1, -1], dtype=torch.long)

        total, comps = mixer_loss_fn(
            out_seq2seq=yhat,
            out_linear=out_lin,
            target_seq2seq=target_seq,
            target_linear=target_lin,
            gold_num_codes=counts,
            occupational_loss_mask=occ_mask,
            count_logits=count_logits,
            abstention_logits=abs_logits,
            abstention_target=abs_target,
            return_components=True,
        )
        self.assertTrue(torch.isfinite(total).item())
        self.assertGreater(comps["seq2seq_component"], 0.0)
        self.assertGreater(comps["seq2seq_stop"], 0.0)
        self.assertEqual(comps["valid_occupational_rows"], 3)
        self.assertEqual(comps["valid_abstention_rows"], 2)
        total.backward()
        self.assertTrue(torch.isfinite(yhat.grad).all().item())

        # Case 2: ALL-MASKED batch (0 valid occupational rows, all abstention_target == -1) -> finite 0.0!
        tb_empty = build_canonical_pst2_targets_and_masks(
            code_sets=[[], ["TBD"]],
            formatter=fmt,
            lookup=lookup,
        )
        yhat_e = torch.randn(2, 46, vocab_size, requires_grad=True)
        out_lin_e = torch.randn(2, 6, requires_grad=True)
        cnt_e = torch.randn(2, 6, requires_grad=True)
        abs_e = torch.randn(2, requires_grad=True)
        total_e = mixer_loss_fn(
            out_seq2seq=yhat_e,
            out_linear=out_lin_e,
            target_seq2seq=torch.from_numpy(tb_empty.target_seq),
            target_linear=torch.zeros(2, 6),
            gold_num_codes=torch.from_numpy(tb_empty.distinct_counts),
            occupational_loss_mask=torch.from_numpy(tb_empty.occupational_loss_mask),
            count_logits=cnt_e,
            abstention_logits=abs_e,
            abstention_target=torch.tensor([-1, -1], dtype=torch.long),
        )
        self.assertTrue(torch.isfinite(total_e).item())
        self.assertAlmostEqual(float(total_e.item()), 0.0, places=6)
        total_e.backward()

        # Case 3: legacy BlockOrderInvariantLoss with guard_all_positive_gate=True on all-positive batch
        legacy_loss = BlockOrderInvariantLoss(
            pad_idx=PAD_IDX,
            nb_blocks=5,
            block_size=9,
            guard_all_positive_gate=True,
            debug=True,
        )
        tb_pos = build_canonical_pst2_targets_and_masks(
            code_sets=[[c[0], c[1]], [c[2], c[3]]],
            formatter=fmt,
            lookup=lookup,
        )
        yhat_pos = torch.randn(2, 46, vocab_size)
        _ = legacy_loss(yhat_pos, torch.from_numpy(tb_pos.target_seq), gold_num_codes=torch.tensor([2, 2]))
        self.assertGreater(float(legacy_loss.last_debug["gate_loss"].item()), 0.0)

        # Case 4: measure_encoder_grad_contributions without mutating .grad
        class _TinyEnc(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(4, 4)

        enc_mod = _TinyEnc()
        x = torch.randn(2, 4)
        h = enc_mod.encoder(x)
        report = measure_encoder_grad_contributions(
            enc_mod,
            {"seq2seq": (h ** 2).sum(), "flat": (h * 0.5).sum()},
            retain_graph=False,
        )
        self.assertIsNone(enc_mod.encoder.weight.grad)
        self.assertAlmostEqual(sum(report["grad_shares"].values()), 1.0, places=5)

    def test_decoder_memory_padding_mask_invariance_and_model_opt_in_heads(self):
        from histocc.layers.decoder import TransformerDecoder
        from histocc.model_assets import Seq2SeqMixerOccCANINE

        torch.manual_seed(0)
        dec = TransformerDecoder(
            num_decoder_layers=1,
            emb_size=16,
            nhead=4,
            vocab_size=20,
            dim_feedforward=32,
            dropout=0.0,
        ).eval()

        mem1 = torch.randn(2, 6, 16)
        mem2 = mem1.clone()
        mem2[:, 4:, :] = 999.0  # perturb padded positions ONLY
        attn_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0]])
        mem_pad_mask = compute_canine_downsampled_padding_mask(attn_mask, memory_len=6)
        tgt = torch.tensor([[BOS_IDX, 5, 6], [BOS_IDX, 7, 8]])
        tgt_mask = torch.triu(torch.full((3, 3), float("-inf")), diagonal=1)

        out1 = dec(mem1, tgt, tgt_mask, None, memory_key_padding_mask=mem_pad_mask)
        out2 = dec(mem2, tgt, tgt_mask, None, memory_key_padding_mask=mem_pad_mask)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-5))

        # Test Seq2SeqMixerOccCANINE opt-in heads + legacy state_dict compatibility
        class _StubEncoder(nn.Module):
            class _Cfg:
                hidden_size = 16
                downsampling_rate = 4

            def __init__(self):
                super().__init__()
                self.config = self._Cfg()
                self.emb = nn.Embedding(64, 16)

            @property
            def base_model(self):
                return self

            def forward(self, input_ids, attention_mask):
                h = self.emb(input_ids.clamp(0, 63))
                pooled = h[:, 0, :]
                return types.SimpleNamespace(last_hidden_state=h, pooler_output=pooled)

        legacy_model = Seq2SeqMixerOccCANINE(
            model_domain="Multilingual_CANINE",
            num_classes=[20] * 10,
            num_classes_flat=8,
            encoder=_StubEncoder(),
        )
        legacy_keys = set(legacy_model.state_dict().keys())
        self.assertFalse(any("abstention_head" in k for k in legacy_keys))
        self.assertFalse(any("count_head" in k for k in legacy_keys))

        v2_model = Seq2SeqMixerOccCANINE(
            model_domain="Multilingual_CANINE",
            num_classes=[20] * 10,
            num_classes_flat=8,
            use_encoder_padding_mask=True,
            enable_abstention_head=True,
            enable_count_head=True,
            count_num_classes=6,
            encoder=_StubEncoder(),
        )
        v2_keys = set(v2_model.state_dict().keys())
        self.assertTrue(any("abstention_head" in k for k in v2_keys))
        self.assertTrue(any("count_head" in k for k in v2_keys))

        inp = torch.randint(0, 60, (2, 8))
        am = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0]])
        out_s2s, out_lin, aux = v2_model(inp, am, tgt, tgt_mask, None, return_aux=True)
        self.assertEqual(tuple(out_s2s.shape), (2, 3, 21))
        self.assertEqual(tuple(out_lin.shape), (2, 8))
        self.assertEqual(tuple(aux["abstention_logits"].shape), (2,))
        self.assertEqual(tuple(aux["count_logits"].shape), (2, 6))

        # preserve_model_training_mode on real nn.Module
        v2_model.train()
        with preserve_model_training_mode(v2_model):
            self.assertFalse(v2_model.training)
        self.assertTrue(v2_model.training)


if __name__ == "__main__":
    unittest.main()
