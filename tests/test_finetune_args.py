"""
Test that the finetune scripts correctly parse the new arguments for
AMP mixed precision and num-workers.
"""
import unittest
import sys
import os
from unittest.mock import patch
from io import StringIO

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class TestFinetuneArgParsing(unittest.TestCase):
    """Test that argument parsing works correctly for finetune scripts."""
    
    def test_gate_staged_requires_compatible_evaluations(self):
        from finetune import parse_args
        args = ["--input-profile", "pst2_v2", "--eval-interval", "1000"]
        self.assertEqual(parse_args(args).quota_schedule_mode, "fixed")
        args.extend(["--quota-schedule-mode", "gate_staged", "--full-val-interval", "2000"])
        self.assertEqual(parse_args(args).quota_schedule_mode, "gate_staged")
        for extra in [["--full-val-interval", "2500"], ["--no-eval-free-decoding"],
                      ["--late-grad-accum", "4"], ["--sampler-final-natural-start-step", "5000"]]:
            with self.assertRaises(ValueError):
                parse_args(args + extra)

    def test_finetune_py_args(self):
        """Test that finetune.py accepts --num-workers and --use-amp arguments."""
        # We can't import finetune.py directly because it needs torch
        # Instead, we'll just verify the script exists and has our changes
        finetune_path = os.path.join(os.path.dirname(__file__), '..', 'finetune.py')
        self.assertTrue(os.path.exists(finetune_path), "finetune.py should exist")
        
        with open(finetune_path, 'r') as f:
            content = f.read()
            # Check that the arguments are defined
            self.assertIn("--num-workers", content, 
                         "finetune.py should have --num-workers argument")
            self.assertIn("--use-amp", content, 
                         "finetune.py should have --use-amp argument")
            # Check that num_workers is used in dataloader_kwargs or passed to DataLoader
            self.assertTrue(
                "num_workers=args.num_workers" in content or 
                "'num_workers': args.num_workers" in content,
                "finetune.py should pass num_workers to DataLoader"
            )
            # Check that use_amp is passed to train function
            self.assertIn("use_amp=args.use_amp", content,
                         "finetune.py should pass use_amp to train function")
    
    def test_finetune_py_all_codes_args(self):
        """Test that finetune.py accepts --all-codes-file and --all-codes-col arguments."""
        finetune_path = os.path.join(os.path.dirname(__file__), '..', 'finetune.py')
        self.assertTrue(os.path.exists(finetune_path), "finetune.py should exist")
        
        with open(finetune_path, 'r') as f:
            content = f.read()
            # Check that the arguments are defined
            self.assertIn("--all-codes-file", content, 
                         "finetune.py should have --all-codes-file argument")
            self.assertIn("--all-codes-col", content, 
                         "finetune.py should have --all-codes-col argument")
            # Check that all_codes_file is passed to prepare_data
            self.assertIn("all_codes_file=args.all_codes_file", content,
                         "finetune.py should pass all_codes_file to prepare_data")
            self.assertIn("all_codes_col=args.all_codes_col", content,
                         "finetune.py should pass all_codes_col to prepare_data")
    
    def test_finetune_cli_parse_args_behavior(self):
        """Test real CLI argument parsing behavior on the supported finetune.py entrypoint."""
        import finetune

        # Legacy default parsing keeps backward-compatible flags and defaults.
        legacy_args = finetune.parse_args([
            "--num-workers", "4",
            "--use-amp",
            "--all-codes-file", "scheme.csv",
            "--all-codes-col", "label",
        ])
        self.assertEqual(legacy_args.num_workers, 4)
        self.assertTrue(legacy_args.use_amp)
        self.assertEqual(legacy_args.all_codes_file, "scheme.csv")
        self.assertEqual(legacy_args.all_codes_col, "label")
        self.assertEqual(legacy_args.loss_objective, "legacy_order_invariant")
        self.assertFalse(legacy_args.eval_free_decoding)

        # PST2 v2 profile defaults and contract enforcement.
        v2_args = finetune.parse_args([
            "--input-profile", "pst2_v2",
            "--num-workers", "8",
            "--use-amp",
            "--all-codes-file", "pst2_scheme.csv",
            "--all-codes-col", "label",
            "--pst2-lookup", "PST2_Code_Lookup.json",
            "--expected-lookup-sha256", "83a66e9ca300c671f921ab2e3e94e5a3c440a2d654eb8c4126988dd1549cdc12",
            "--resume-mode", "auto",
        ])
        self.assertEqual(v2_args.input_profile, "pst2_v2")
        self.assertEqual(v2_args.block_size, 9)
        self.assertEqual(v2_args.loss_objective, "canonical_pst2")
        self.assertEqual(v2_args.sampler_mode, "joint_stratified")
        self.assertEqual(v2_args.sampler_phase, "multi_target_quota")
        self.assertEqual(v2_args.augmentation_mode, "clean_baseline")
        self.assertTrue(v2_args.eval_free_decoding)
        self.assertTrue(v2_args.enforce_min_multi_target_quota)
        self.assertAlmostEqual(v2_args.min_multi_target_quota, 0.9)
        self.assertAlmostEqual(v2_args.min_double_ratio, 0.9)
        # Without explicit baseline JSON or full pre-trained checkpoint, do not measure random step-0
        # decoder metrics as a hard non-regression baseline.
        self.assertFalse(v2_args.measure_baseline_before_train)
        self.assertFalse(v2_args.require_measured_baseline)
        # Negative pool stays strictly opt-in by default.
        self.assertIsNone(v2_args.negative_pool_dir)
        self.assertEqual(v2_args.max_negative_share, 0.0)
        self.assertEqual(v2_args.max_synthetic_negative_share, 0.0)

        # Explicit --baseline-metrics-json enables required measured baseline without step-0 eval.
        v2_with_base = finetune.parse_args([
            "--input-profile", "pst2_v2",
            "--baseline-metrics-json", "baseline_val_metrics.json",
        ])
        self.assertTrue(v2_with_base.require_measured_baseline)
        self.assertFalse(v2_with_base.measure_baseline_before_train)

        # Full pre-trained checkpoint (without --only-encoder) enables step-0 baseline measurement.
        v2_full_init = finetune.parse_args([
            "--input-profile", "pst2_v2",
            "--initial-checkpoint", "full_v2.bin",
            "--resume-mode", "init",
        ])
        self.assertTrue(v2_full_init.require_measured_baseline)
        self.assertTrue(v2_full_init.measure_baseline_before_train)

        # Disallowed legacy shortcuts & sub-0.90 quotas under pst2_v2 fail explicitly.
        with self.assertRaises(ValueError):
            finetune.parse_args(["--input-profile", "pst2_v2", "--all-codes-file", "scheme.csv"])
        with self.assertRaises(ValueError):
            finetune.parse_args(["--input-profile", "pst2_v2", "--drop-bad-labels"])
        with self.assertRaises(ValueError):
            finetune.parse_args(["--input-profile", "pst2_v2", "--min-double-ratio", "0.5"])
        with self.assertRaises(ValueError):
            finetune.parse_args(["--input-profile", "pst2_v2", "--min-multi-target-quota", "0.8"])
        with self.assertRaises(ValueError):
            finetune.parse_args(["--input-profile", "pst2_v2", "--no-enforce-min-multi-target-quota"])
        with self.assertRaises(ValueError):
            finetune.parse_args(["--input-profile", "pst2_v2", "--augmentation-mode", "legacy"])

    def test_finetune_2_forwarding_shim(self):
        """Test that retained cluster compatibility shim finetune-2.py delegates to finetune.main."""
        shim_path = os.path.join(os.path.dirname(__file__), '..', 'finetune-2.py')
        self.assertTrue(os.path.exists(shim_path), "finetune-2.py compatibility shim should exist")
        with open(shim_path, 'r', encoding='utf-8') as f:
            content = f.read()
        self.assertIn("from finetune import main", content)
        self.assertIn("main()", content)
    
    def test_seq2seq_mixer_engine_imports(self):
        """Test that seq2seq_mixer_engine.py imports AMP components."""
        engine_path = os.path.join(os.path.dirname(__file__), '..', 'histocc', 'seq2seq_mixer_engine.py')
        self.assertTrue(os.path.exists(engine_path), 
                       "histocc/seq2seq_mixer_engine.py should exist")
        
        with open(engine_path, 'r') as f:
            content = f.read()
            # Check that AMP imports are present
            self.assertIn("from torch.amp import autocast, GradScaler", content,
                         "seq2seq_mixer_engine.py should import AMP components")
            # Check that scaler parameter is in function signature
            self.assertIn("scaler: GradScaler | None = None", content,
                         "train_one_epoch should accept scaler parameter")
            # Check that use_amp parameter is in train function
            self.assertIn("use_amp: bool = False", content,
                         "train function should accept use_amp parameter")
            # Check that GradScaler is initialized
            self.assertIn("scaler = GradScaler('cuda') if use_amp else None", content,
                         "train function should initialize GradScaler when use_amp is True")
    
    def test_prediction_assets_finetune_signature(self):
        """Test that the OccCANINE.finetune method accepts num_workers and use_amp."""
        prediction_assets_path = os.path.join(os.path.dirname(__file__), '..', 'histocc', 'prediction_assets.py')
        self.assertTrue(os.path.exists(prediction_assets_path), 
                       "histocc/prediction_assets.py should exist")
        
        with open(prediction_assets_path, 'r') as f:
            content = f.read()
            # Check that the parameters are in the finetune signature
            self.assertIn("num_workers: int = 0", content,
                         "finetune method should accept num_workers parameter")
            self.assertIn("use_amp: bool = False", content,
                         "finetune method should accept use_amp parameter")
            # Check that they're used in the method
            self.assertTrue(
                "num_workers=num_workers" in content or 
                "'num_workers': num_workers" in content,
                "finetune method should pass num_workers to DataLoader"
            )
            self.assertIn("use_amp=use_amp", content,
                         "finetune method should pass use_amp to train function")


class TestAMPImplementation(unittest.TestCase):
    """Test the AMP implementation details."""
    
    def test_amp_autocast_usage(self):
        """Test that autocast is used when scaler is present."""
        engine_path = os.path.join(os.path.dirname(__file__), '..', 'histocc', 'seq2seq_mixer_engine.py')
        
        with open(engine_path, 'r') as f:
            content = f.read()
            # Check that autocast is used conditionally
            self.assertIn("if scaler is not None:", content,
                         "Should check if scaler is provided")
            self.assertIn("with autocast('cuda'):", content,
                         "Should use autocast when scaler is present")
            # Check that scaler is used for backward pass
            self.assertIn("scaler.scale(loss).backward()", content,
                         "Should use scaler.scale() for backward pass")
            self.assertIn("scaler.step(optimizer)", content,
                         "Should use scaler.step() instead of optimizer.step()")
            self.assertIn("scaler.update()", content,
                         "Should call scaler.update()")
            # Check that gradient unscaling is done before clipping
            self.assertIn("scaler.unscale_(optimizer)", content,
                         "Should unscale gradients before clipping")


if __name__ == '__main__':
    unittest.main()
