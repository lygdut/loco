import io
import unittest

import torch

from loco import LoCoAdamW


def projected_group(parameters, name, direction="right"):
    return {
        "params": list(parameters),
        "rank": 2,
        "scale": 1.0,
        "projector_group": name,
        "proj_direction": direction,
    }


class LoCoOptimizerTest(unittest.TestCase):
    def test_metadata_is_explicit(self):
        parameter = torch.nn.Parameter(torch.randn(4, 4))
        with self.assertRaisesRegex(ValueError, "proj_direction"):
            LoCoAdamW([{"params": [parameter], "rank": 2}])

    def test_left_and_right_updates(self):
        cases = [
            ((8, 6), "right"),
            ((8, 6), "left"),
        ]
        for index, (shape, direction) in enumerate(cases):
            parameter = torch.nn.Parameter(torch.randn(*shape))
            before = parameter.detach().clone()
            optimizer = LoCoAdamW(
                [
                    projected_group([parameter], f"case-{index}", direction)
                ],
                lr=1e-3,
                oversampling=2,
                krylov_q=1,
                max_refine_iters=4,
            )
            parameter.square().mean().backward()
            optimizer.step()
            self.assertFalse(torch.equal(before, parameter))
            self.assertEqual(len(optimizer.projectors[parameter.device]), 1)

    def test_same_shape_projector_is_shared(self):
        first = torch.nn.Parameter(torch.randn(8, 6))
        second = torch.nn.Parameter(torch.randn(8, 6))
        optimizer = LoCoAdamW(
            [
                projected_group([first, second], "shared-input")
            ],
            lr=1e-3,
            oversampling=2,
            krylov_q=1,
            max_refine_iters=4,
        )
        (first.square().mean() + second.square().mean()).backward()
        optimizer.step()
        projectors = optimizer.projectors[first.device]
        self.assertEqual(len(projectors), 1)
        self.assertEqual(next(iter(projectors.values())).shape, (6, 2))

    def test_checkpoint_round_trip_restores_shared_state(self):
        parameter = torch.nn.Parameter(torch.randn(8, 6))
        metadata = projected_group([parameter], "checkpoint")
        optimizer = LoCoAdamW(
            [metadata],
            lr=1e-3,
            oversampling=2,
            krylov_q=1,
            max_refine_iters=4,
        )
        parameter.square().mean().backward()
        optimizer.step()

        buffer = io.BytesIO()
        torch.save(optimizer.state_dict(), buffer)
        buffer.seek(0)
        saved = torch.load(buffer)

        restored_parameter = torch.nn.Parameter(parameter.detach().clone())
        restored = LoCoAdamW(
            [projected_group([restored_parameter], "checkpoint")],
            lr=1e-3,
            oversampling=2,
            krylov_q=1,
            max_refine_iters=4,
        )
        restored.load_state_dict(saved)
        self.assertEqual(restored.completed_step, 1)
        self.assertEqual(len(restored.projectors[restored_parameter.device]), 1)

    def test_group_can_fall_back_before_projector_exists(self):
        parameter = torch.nn.Parameter(torch.randn(6, 8))
        optimizer = LoCoAdamW(
            [
                projected_group([parameter], "late-gradient")
            ],
            lr=1e-3,
            update_proj_gap=10,
            oversampling=2,
            krylov_q=1,
            max_refine_iters=4,
        )
        optimizer.step()
        parameter.square().mean().backward()
        optimizer.step()
        self.assertEqual(optimizer.state[parameter]["exp_avg"].shape, (6, 8))


if __name__ == "__main__":
    unittest.main()
