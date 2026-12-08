"""SideKickV4: phase-driven head yaw (~30-45°) instead of v3 damping."""

import math
from types import SimpleNamespace
import unittest

import torch

from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_sidekick_v4_env_cfg import (
    HEAD_ROLL_WEIGHT,
    HEAD_YAW_AMPLITUDE,
    HEAD_YAW_WEIGHT,
)

TASK = "Mjlab-SideKickV4-Flat-Backlash-MicroDuck-HD1910-Feetech"


def yaw_env():
    names = ["head_yaw"]
    raw = torch.zeros(1, 1)
    asset = SimpleNamespace(
        joint_names=names,
        data=SimpleNamespace(
            joint_pos=raw,
            joint_pos_biased=raw.clone(),
            default_joint_pos=torch.zeros_like(raw),
        ),
    )
    command = torch.tensor([[1.0, 0.0, 0.0]])
    env = SimpleNamespace(
        scene={"robot": asset},
        command_manager=SimpleNamespace(get_command=lambda _: command),
    )
    return env, SimpleNamespace(name="robot", joint_ids=[0]), command


class SideKickV4CfgTests(unittest.TestCase):
    def test_yaw_dance_replaces_v3_damping(self):
        cfg = load_env_cfg(TASK)
        yaw = cfg.rewards["head_yaw_dance"]
        self.assertIs(yaw.func, mdp.sidekick_reference_head_yaw_dance)
        self.assertEqual(yaw.weight, HEAD_YAW_WEIGHT)
        self.assertGreater(yaw.weight, 0)
        self.assertEqual(yaw.params["amplitude"], HEAD_YAW_AMPLITUDE)
        self.assertEqual(yaw.params["asset_cfg"].joint_names, (r"^head_yaw$",))
        roll = cfg.rewards["head_roll_center"]
        self.assertIs(roll.func, mdp.sidekick_reference_head_sway_amp)
        self.assertEqual(roll.weight, HEAD_ROLL_WEIGHT)
        self.assertEqual(roll.params["asset_cfg"].joint_names, (r"^head_roll$",))
        # v3's damping terms must not leak into v4.
        self.assertNotIn("head_sway_amp", cfg.rewards)
        self.assertNotIn("head_sway_speed", cfg.rewards)
        self.assertIn("head_pitch_hold", cfg.rewards)
        self.assertIn("dance/head_yaw_deg", cfg.metrics)

    def test_yaw_target_follows_the_half_frequency_clock(self):
        env, cfg, command = yaw_env()
        yaw = env.scene["robot"].data.joint_pos_biased

        # theta = 0 -> target 0.
        yaw[0, 0] = 0.0
        self.assertAlmostEqual(
            mdp.sidekick_reference_head_yaw_dance(env, cfg)[0].item(), 1.0, places=6,
        )

        # theta = pi/2 (kick peak) -> target 0.65 * sin(pi/4) ≈ 0.46 rad.
        command[0] = torch.tensor([0.0, 1.0, 0.0])
        target = HEAD_YAW_AMPLITUDE * math.sin(math.pi / 4)
        yaw[0, 0] = target
        self.assertAlmostEqual(
            mdp.sidekick_reference_head_yaw_dance(env, cfg)[0].item(), 1.0, places=6,
        )
        yaw[0, 0] = 0.0
        self.assertLess(mdp.sidekick_reference_head_yaw_dance(env, cfg)[0].item(), 0.2)

        # theta = pi (mid-sway) -> full amplitude.
        command[0] = torch.tensor([-1.0, 0.0, 0.0])
        yaw[0, 0] = HEAD_YAW_AMPLITUDE
        self.assertAlmostEqual(
            mdp.sidekick_reference_head_yaw_dance(env, cfg)[0].item(), 1.0, places=6,
        )

        # theta = -pi/2 -> opposite direction.
        command[0] = torch.tensor([0.0, -1.0, 0.0])
        yaw[0, 0] = -target
        self.assertAlmostEqual(
            mdp.sidekick_reference_head_yaw_dance(env, cfg)[0].item(), 1.0, places=6,
        )


if __name__ == "__main__":
    unittest.main()
