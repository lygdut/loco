import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from torch import nn

from evaluate.qwen3_math10k import (
    checkpoint_fingerprint,
    ensure_run_manifest,
)
from train.qwen3_math10k import (
    RunConfig,
    build_loco_optimizer,
    validate_reproduction_config,
)


class FakeQwenLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(2560, 4096, bias=False, device="meta")
        self.k_proj = nn.Linear(2560, 1024, bias=False, device="meta")
        self.v_proj = nn.Linear(2560, 1024, bias=False, device="meta")
        self.o_proj = nn.Linear(4096, 2560, bias=False, device="meta")
        self.up_proj = nn.Linear(2560, 9728, bias=False, device="meta")
        self.gate_proj = nn.Linear(2560, 9728, bias=False, device="meta")
        self.down_proj = nn.Linear(9728, 2560, bias=False, device="meta")


class FakeQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(FakeQwenLayer() for _ in range(36))


class QwenGroupingTests(unittest.TestCase):
    def test_fixed_grouping_has_expected_cardinality_and_shapes(self):
        _, _, manifest = build_loco_optimizer(RunConfig(), FakeQwen())
        counts = Counter(row["projector_group"] for row in manifest)
        self.assertEqual(
            counts,
            {"q": 36, "kv": 72, "o": 36, "up_gate": 72, "down": 36},
        )
        shapes = defaultdict(set)
        for row in manifest:
            shapes[row["projector_group"]].add(tuple(row["shape"]))
        self.assertEqual(
            dict(shapes),
            {
                "q": {(4096, 2560)},
                "kv": {(1024, 2560)},
                "o": {(2560, 4096)},
                "up_gate": {(9728, 2560)},
                "down": {(2560, 9728)},
            },
        )

    def test_eval_batch_size_is_part_of_fixed_recipe(self):
        validate_reproduction_config(RunConfig())
        changed = RunConfig(eval_batch_size=8)
        with self.assertRaisesRegex(ValueError, "eval_batch_size"):
            validate_reproduction_config(changed)


class EvaluationManifestTests(unittest.TestCase):
    @staticmethod
    def _checkpoint(root: Path) -> Path:
        checkpoint = root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}\n", encoding="utf-8")
        (checkpoint / "model.safetensors").write_bytes(b"fixed-test-weights")
        return checkpoint

    def test_identical_manifest_resumes_but_protocol_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = self._checkpoint(root)
            output = root / "evaluation"
            output.mkdir()
            expected = {
                "protocol_version": 1,
                "checkpoint_fingerprint": checkpoint_fingerprint(checkpoint),
            }
            ensure_run_manifest(output, expected)
            ensure_run_manifest(output, expected)
            changed = json.loads(json.dumps(expected))
            changed["protocol_version"] = 2
            with self.assertRaisesRegex(ValueError, "different checkpoint or protocol"):
                ensure_run_manifest(output, changed)

    def test_checkpoint_byte_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = self._checkpoint(root)
            output = root / "evaluation"
            output.mkdir()
            expected = {
                "protocol_version": 1,
                "checkpoint_fingerprint": checkpoint_fingerprint(checkpoint),
            }
            ensure_run_manifest(output, expected)
            (checkpoint / "model.safetensors").write_bytes(b"changed-test-weights")
            changed = {
                "protocol_version": 1,
                "checkpoint_fingerprint": checkpoint_fingerprint(checkpoint),
            }
            with self.assertRaisesRegex(ValueError, "different checkpoint or protocol"):
                ensure_run_manifest(output, changed)


if __name__ == "__main__":
    unittest.main()
