"""SideKickV3: head-sway damping on top of the v2 head fix."""

from types import SimpleNamespace
import unittest

import torch

from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_sidekick_v3_env_cfg import (
    HEAD_SWAY_AMP_WEIGHT,
    HEAD_SWAY_SPEED_WEIGHT,
)

TASK = "Mjlab-SideKickV3-Flat-Backlash-MicroDuck-HD1910-Feetech"


def sway_env():
    names = ["head_yaw", "head_roll", "neck_pitch", "head_pitch"]
    raw = torch.zeros(2, 4)
    asset = SimpleNamespace(
        joint_names=names,
        data=SimpleNamespace(
            joint_pos=raw,
            joint_pos_biased=raw.clone(),
            joint_vel=raw.clone(),
            default_joint_pos=torch.zeros_like(raw),
            default_joint_vel=torch.zeros_like(raw),
        ),
    )
    env = SimpleNamespace(scene={"robot": asset})
    return env, SimpleNamespace(name="robot", joint_ids=[0, 1])


class SideKickV3CfgTests(unittest.TestCase):
    def test_sway_terms_select_yaw_roll_only(self):
        cfg = load_env_cfg(TASK)
        amp = cfg.rewards["head_sway_amp"]
        self.assertIs(amp.func, mdp.sidekick_reference_head_sway_amp)
        self.assertEqual(amp.weight, HEAD_SWAY_AMP_WEIGHT)
        self.assertGreater(amp.weight, 0)
        self.assertEqual(amp.params["asset_cfg"].joint_names, (r"^(head_yaw|head_roll)$",))
        speed = cfg.rewards["head_sway_speed"]
        self.assertIs(speed.func, mdp.sidekick_reference_head_sway_speed)
        self.assertEqual(speed.weight, HEAD_SWAY_SPEED_WEIGHT)
        self.assertLess(speed.weight, 0)
        self.assertEqual(speed.params["asset_cfg"].joint_names, (r"^(head_yaw|head_roll)$",))
        # The v2 pitch fix must survive the v3 overlay.
        self.assertIs(cfg.rewards["head_pitch_hold"].func, mdp.sidekick_reference_head_pitch)
        self.assertIs(cfg.rewards["head_pitch_bias"].func, mdp.sidekick_reference_head_pitch_bias)
        self.assertIn("dance/head_sway_deg", cfg.metrics)
        self.assertIn("dance/head_sway_rate", cfg.metrics)

    def test_amp_rewards_home_and_prices_large_sway(self):
        env, cfg = sway_env()
        torch.testing.assert_close(mdp.sidekick_reference_head_sway_amp(env, cfg), torch.ones(2))
        env.scene["robot"].data.joint_pos_biased[0, :2] = 0.5  # yaw + roll swing
        self.assertLess(mdp.sidekick_reference_head_sway_amp(env, cfg)[0].item(), .1)
        self.assertEqual(mdp.sidekick_reference_head_sway_amp(env, cfg)[1].item(), 1.)
        # Pitch is not part of the sway selection.
        env.scene["robot"].data.joint_pos_biased[0, :2] = 0.
        env.scene["robot"].data.joint_pos_biased[0, 2] = 0.6
        env.scene["robot"].data.joint_pos_biased[0, 3] = 0.6
        torch.testing.assert_close(mdp.sidekick_reference_head_sway_amp(env, cfg), torch.ones(2))

    def test_speed_cost_is_zero_at_rest_and_prices_fast_swing(self):
        env, cfg = sway_env()
        self.assertEqual(mdp.sidekick_reference_head_sway_speed(env, cfg).count_nonzero(), 0)
        env.scene["robot"].data.joint_vel[:, 0] = 3.0
        torch.testing.assert_close(
            mdp.sidekick_reference_head_sway_speed(env, cfg), torch.full((2,), 4.5),
        )
        self.assertGreater(mdp.sidekick_reference_head_sway_metric(env, cfg, "rate").max().item(), 1.)
        self.assertEqual(mdp.sidekick_reference_head_sway_metric(env, cfg, "deg").count_nonzero(), 0)


if __name__ == "__main__":
    unittest.main()
