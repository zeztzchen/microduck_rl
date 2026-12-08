"""Side-kick reference v3: head-sway damping on top of the v2 head fix.

v2 (2026-12-08) added ``head_pitch_hold`` + ``head_pitch_bias`` and stopped the
whole head from drooping forward — the upright head clearly helps balance.
What it did NOT score was head_yaw / head_roll: in the trained v2 policy the
38%-of-mass head still swung side to side too fast and too far, which is bad
for sim2real (neck servos are the weakest link and the camera is on that head).

v3 keeps the v2 pitch hold and DC droop penalty and adds two balance-gated
terms on the yaw/roll pair:

* ``head_sway_amp``   — HOME Gaussian, std 0.30 rad (~17°), weight 0.5.
  ±10° of lateral motion (what a single-support kick actually needs) stays
  cheap; a 30°+ swing is priced.
* ``head_sway_speed`` — mean(qdot²) over yaw/roll, weight -0.05 per (rad/s)².
  A wide amplitude Gaussian still lets a fast swing through as long as it
  returns, so speed is priced separately.

Both are multiplied by ``sidekick_dance_balance``: when the trunk is low or
tilted the tax disappears, so the head remains free to move fast for a
recovery or a hard balance correction. The foot-lift / support-contact /
balance stack is untouched — the alternating single-support objective (the
part that must not regress) is exactly the v2 one.

Task ids (HD-1910 Feetech):
  Mjlab-SideKickV3-Flat-MicroDuck-HD1910-Feetech
  Mjlab-SideKickV3-Flat-Backlash-MicroDuck-HD1910-Feetech
"""

from copy import deepcopy

from mjlab.managers import RewardTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_sidekick_reference_env_cfg import (
    STAND_Z,
    MicroduckSideKickReferenceRlCfg,
    make_microduck_sidekick_reference_env_cfg,
)

EXPERIMENT_NAME = "sidekick_reference_v3"
HEAD_SWAY_STD = 0.30            # rad (~17°): free zone for balance corrections
HEAD_SWAY_AMP_WEIGHT = 0.5
HEAD_SWAY_SPEED_WEIGHT = -0.05  # per (rad/s)², balance-gated


def _head_sway_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=(r"^(head_yaw|head_roll)$",))


def make_microduck_sidekick_v3_env_cfg(
    play: bool = False, rough: bool = False, robot_cfg=None,
):
    if rough:
        raise ValueError("SideKickV3 supports flat terrain only")
    cfg = make_microduck_sidekick_reference_env_cfg(play=play, robot_cfg=robot_cfg)

    cfg.rewards["head_sway_amp"] = RewardTermCfg(
        func=mdp.sidekick_reference_head_sway_amp,
        weight=HEAD_SWAY_AMP_WEIGHT,
        params={
            "std": HEAD_SWAY_STD,
            "stand_height": STAND_Z,
            "asset_cfg": _head_sway_cfg(),
        },
    )
    cfg.rewards["head_sway_speed"] = RewardTermCfg(
        func=mdp.sidekick_reference_head_sway_speed,
        weight=HEAD_SWAY_SPEED_WEIGHT,
        params={"stand_height": STAND_Z, "asset_cfg": _head_sway_cfg()},
    )
    for key, kind in (("head_sway_deg", "deg"), ("head_sway_rate", "rate")):
        cfg.metrics[f"dance/{key}"] = MetricsTermCfg(
            func=mdp.sidekick_reference_head_sway_metric,
            params={"asset_cfg": _head_sway_cfg(), "kind": kind},
        )
    return cfg


MicroduckSideKickV3RlCfg = deepcopy(MicroduckSideKickReferenceRlCfg)
MicroduckSideKickV3RlCfg.experiment_name = EXPERIMENT_NAME
MicroduckSideKickV3RlCfg.run_name = EXPERIMENT_NAME

MicroduckSideKickV3HD1910FeetechRlCfg = deepcopy(MicroduckSideKickV3RlCfg)
MicroduckSideKickV3HD1910FeetechRlCfg.experiment_name = f"{EXPERIMENT_NAME}_hd1910_feetech"
MicroduckSideKickV3HD1910FeetechRlCfg.run_name = f"{EXPERIMENT_NAME}_hd1910_feetech"
