"""Exercise the actual loop with a deterministic clock and a stand-in model."""
import contextlib
import io
import itertools
import math
import unittest
from pathlib import Path
from unittest.mock import MagicMock


def run_loop(loss=1.0, budget=3):
    text = (Path(__file__).resolve().parents[1] / "train.py").read_text(encoding="utf-8")
    # Skip imports and hardware setup, including the kernel download.
    loop = text[text.index("t_start_training ="):]
    clock = MagicMock()
    clock.time.side_effect = range(100)
    model = MagicMock()
    model.return_value.detach.return_value.item.return_value = loss
    torch = MagicMock()
    torch.cuda.max_memory_allocated.return_value = 0
    namespace = {
        "model": model, "time": clock, "gc": MagicMock(), "torch": torch, "math": math,
        "get_lr_multiplier": float, "get_muon_momentum": float, "get_weight_decay": float,
        "evaluate_bpb": lambda *_: 1.0, "tokenizer": None, "DEVICE_BATCH_SIZE": 1,
        "optimizer": MagicMock(), "train_loader": itertools.repeat((0, 0, 0)),
        "autocast_ctx": contextlib.nullcontext(), "grad_accum_steps": 1, "x": 0, "y": 0,
        "TOTAL_BATCH_SIZE": 10, "TIME_BUDGET": budget, "H100_BF16_PEAK_FLOPS": 100,
        "num_flops_per_token": 2, "t_start": 0, "num_params": 1000, "DEPTH": 1,
    }
    with contextlib.redirect_stdout(io.StringIO()):
        exec(loop, namespace)
    return namespace


class TrainingMetricsTests(unittest.TestCase):
    def test_summary_excludes_every_untimed_step(self):
        for seconds in (1, 3, 10):
            with self.subTest(seconds=seconds):
                result = run_loop(budget=seconds)
                self.assertEqual(result["total_training_time"], seconds)
                self.assertEqual(result["mfu"], 20.0)
                self.assertEqual(result["steady_state_mfu"], 20.0)
                self.assertEqual(result["total_tokens"], result["step"] * 10)

    def test_invalid_loss_stops_without_a_score(self):
        for loss in (float("nan"), -math.inf, math.inf, 101):
            with self.subTest(loss=loss):
                with self.assertRaises(SystemExit) as failure:
                    run_loop(loss=loss)
                self.assertEqual(failure.exception.code, 1)
