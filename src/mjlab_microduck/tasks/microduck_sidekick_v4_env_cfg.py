"""Side-kick reference v4: phase-driven head sway, v3's damping removed.

v2 fixed the forward head droop; v3 then damped head yaw/roll amplitude and
speed so hard that the head became almost motionless — it balanced, but the
dance read as a stiff neck. v4 keeps the v2 pitch hold + DC droop penalty and
*drives* a visible head turn instead of suppressing it:

* ``head_yaw_dance`` — track ``0.65 * sin(theta / 2)`` where theta is the
  actor-visible dance clock (``atan2(clock_sin, clock_cos)``). Half frequency
  = one full ±37° left-right sway every 2.4 s (two kicks), peak ~0.85 rad/s.
  It uses the same clock the feet see, so it is intrinsic to the dance and
  needs no head command at deployment (the runtime keeps that slot at zero).
* ``head_roll_center`` — a light HOME Gaussian on head_roll only, so the head
  does not flop onto its ±20° mechanical limit; yaw is free for the dance.

Both are balance-gated like the other head terms, so a stumble or recovery
does not pay for the head moving fast. The foot-lift / support / balance
stack is unchanged from v2/v3. Task ids (HD-1910 Feetech):
  Mjlab-SideKickV4-Flat-MicroDuck-HD1910-Feetech
  Mjlab-SideKickV4-Flat-Backlash-MicroDuck-HD1910-Feetech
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

EXPERIMENT_NAME = "sidekick_reference_v4"
HEAD_YAW_AMPLITUDE = 0.65   # rad (~37°), user request: ~30-45°
HEAD_YAW_STD = 0.30
HEAD_YAW_WEIGHT = 1.0
HEAD_ROLL_STD = 0.25
HEAD_ROLL_WEIGHT = 0.2


def _yaw_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=(r"^head_yaw$",))


def _roll_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=(r"^head_roll$",))


def make_microduck_sidekick_v4_env_cfg(
    play: bool = False, rough: bool = False, robot_cfg=None,
):
    if rough:
        raise ValueError("SideKickV4 supports flat terrain only")
    cfg = make_microduck_sidekick_reference_env_cfg(play=play, robot_cfg=robot_cfg)

    cfg.rewards["head_yaw_dance"] = RewardTermCfg(
        func=mdp.sidekick_reference_head_yaw_dance,
        weight=HEAD_YAW_WEIGHT,
        params={
            "amplitude": HEAD_YAW_AMPLITUDE,
            "std": HEAD_YAW_STD,
            "stand_height": STAND_Z,
            "asset_cfg": _yaw_cfg(),
        },
    )
    cfg.rewards["head_roll_center"] = RewardTermCfg(
        func=mdp.sidekick_reference_head_sway_amp,
        weight=HEAD_ROLL_WEIGHT,
        params={"std": HEAD_ROLL_STD, "stand_height": STAND_Z, "asset_cfg": _roll_cfg()},
    )
    cfg.metrics["dance/head_yaw_deg"] = MetricsTermCfg(
        func=mdp.sidekick_reference_head_sway_metric,
        params={"asset_cfg": _yaw_cfg(), "kind": "deg"},
    )
    cfg.metrics["dance/head_yaw_rate"] = MetricsTermCfg(
        func=mdp.sidekick_reference_head_sway_metric,
        params={"asset_cfg": _yaw_cfg(), "kind": "rate"},
    )
    return cfg


MicroduckSideKickV4RlCfg = deepcopy(MicroduckSideKickReferenceRlCfg)
MicroduckSideKickV4RlCfg.experiment_name = EXPERIMENT_NAME
MicroduckSideKickV4RlCfg.run_name = EXPERIMENT_NAME

MicroduckSideKickV4HD1910FeetechRlCfg = deepcopy(MicroduckSideKickV4RlCfg)
MicroduckSideKickV4HD1910FeetechRlCfg.experiment_name = f"{EXPERIMENT_NAME}_hd1910_feetech"
MicroduckSideKickV4HD1910FeetechRlCfg.run_name = f"{EXPERIMENT_NAME}_hd1910_feetech"

MicroduckSideKickV4HD1910LuwuRlCfg = deepcopy(MicroduckSideKickV4RlCfg)
MicroduckSideKickV4HD1910LuwuRlCfg.experiment_name = f"{EXPERIMENT_NAME}_hd1910_luwu"
MicroduckSideKickV4HD1910LuwuRlCfg.run_name = f"{EXPERIMENT_NAME}_hd1910_luwu"
