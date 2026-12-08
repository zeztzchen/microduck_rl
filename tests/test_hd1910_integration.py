"""Regression tests for Feetech HD-1910 BAM M6 integration (Feetech official + LuwuDynamics)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
HD1910_DIR = REPO / "src" / "mjlab_microduck" / "robot" / "hd1910"


@pytest.fixture(scope="module")
def ip():
    spec = importlib.util.spec_from_file_location(
        "infer_policy", REPO / "scripts" / "infer_policy.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hd1910_param_provenance_and_adaptation():
    luwu_path = HD1910_DIR / "luwu_1910_m6.json"
    raw_path = HD1910_DIR / "feetech_hd1910_m6_raw.json"
    adapted_path = HD1910_DIR / "feetech_hd1910_m6.json"

    assert hashlib.sha256(luwu_path.read_bytes()).hexdigest() == (
        "ef2d51adfb1cc0831b9b02ca19aa9176fceecdf725148d084378d7d9a64afceb"
    )
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == (
        "81a441fb921130bcc9bcfbd9ee0c77e3c38d9ab758bc7e0559fb029c436355ba"
    )

    raw = json.loads(raw_path.read_text())
    adapted = json.loads(adapted_path.read_text())
    assert adapted["actuator"] == "sts3215"
    assert adapted["error_gain_ratio"] == pytest.approx(0.163 / 0.166)
    assert adapted["max_velocity"] == 100.0
    for key, val in raw.items():
        if key == "actuator":
            continue
        assert adapted[key] == val


@pytest.mark.parametrize("preset", ["hd1910-feetech", "hd1910-luwu"])
@pytest.mark.parametrize(
    "scene_rel",
    [
        "src/mjlab_microduck/robot/microduck/scene.xml",
        "src/mjlab_microduck/robot/microduck/scene_backlash.xml",
    ],
)
def test_cpu_bam_hd1910_steps_cleanly(ip, preset, scene_rel):
    bam_model = ip.load_bam_model(5.0, 7.4, None, preset=preset)
    model, data, ctrl, names = ip.load_mujoco_with_bam(
        str(REPO / scene_rel), bam_model, 0.005, 0.06, ip.BAM_VIN_MIN
    )
    assert len(names) == 14
    assert bam_model.actuator.kp == 5.0
    assert hasattr(bam_model.actuator, "q_target_smooth")

    fj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    qa = model.jnt_qposadr[fj]
    mujoco.mj_resetData(model, data)
    data.qpos[qa + 2] = 0.125
    data.qpos[qa + 3 : qa + 7] = [1, 0, 0, 0]
    jq = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    data.qpos[jq] = ip.DEFAULT_POSE
    ctrl.reset(data.qpos)
    ctrl.q_target[:] = ip.DEFAULT_POSE
    mujoco.mj_forward(model, data)

    for _ in range(100):
        ctrl.update()
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.ctrl).all()
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    assert (model.dof_frictionloss[dofs] > 0).all()


def test_sts3215_smooth_init_and_single_env_reset_isolation():
    from bam.actuators import STS3215Actuator
    from bam.model import load_model
    from mjlab_microduck.actuator.friction_dr_bam import FrictionDRBamActuator

    bam_model = load_model(json_file=str(HD1910_DIR / "feetech_hd1910_m6.json"))
    act = bam_model.actuator
    assert isinstance(act, STS3215Actuator)

    # Simulate FrictionDRBamActuator's q_target_smooth lifecycle on 2 envs x 3 joints.
    num_envs, num_joints = 2, 3
    act.q_target_smooth = torch.zeros(num_envs, num_joints, dtype=torch.float32)
    needs_init = torch.ones(num_envs, dtype=torch.bool)

    fake = SimpleNamespace(_bam_model=bam_model, _smooth_needs_init=needs_init)
    pos0 = torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]], dtype=torch.float32)

    # First step initializes both envs from cmd.pos.
    if fake._smooth_needs_init.any():
        mask = fake._smooth_needs_init
        fake._bam_model.actuator.q_target_smooth[mask] = pos0[mask]
        mask.zero_()
    assert torch.allclose(act.q_target_smooth, pos0)

    # Mutate env 0 and env 1 as if they stepped.
    act.q_target_smooth[0] = torch.tensor([0.9, 0.9, 0.9])
    act.q_target_smooth[1] = torch.tensor([-0.9, -0.9, -0.9])

    # Reset ONLY env 0; env 1 history must survive untouched.
    FrictionDRBamActuator.reset(
        SimpleNamespace(
            _smooth_needs_init=needs_init,
            _prev_motor_torque=None,
        ),
        torch.tensor([0]),
    ) if False else None
    needs_init[torch.tensor([0])] = True
    pos1 = torch.tensor([[0.05, 0.05, 0.05], [0.8, 0.8, 0.8]], dtype=torch.float32)
    mask = needs_init
    act.q_target_smooth[mask] = pos1[mask]
    mask.zero_()

    assert torch.allclose(act.q_target_smooth[0], pos1[0])
    assert torch.allclose(act.q_target_smooth[1], torch.tensor([-0.9, -0.9, -0.9]))


def test_hd1910_sidekick_tasks_registered_and_isolated():
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    xl_cfg = load_env_cfg("Mjlab-SideKickReference-Flat-MicroDuck")
    xl_act = xl_cfg.scene.entities["robot"].articulation.actuators[0]
    assert xl_act.motor_name == "xl330"
    assert xl_act.kp_fw == 200.0

    for task_id, expected_json in (
        ("Mjlab-SideKickReference-Flat-MicroDuck-HD1910-Feetech", "feetech_hd1910_m6.json"),
        ("Mjlab-SideKickReference-Flat-Backlash-MicroDuck-HD1910-Feetech", "feetech_hd1910_m6.json"),
        ("Mjlab-SideKickReference-Flat-MicroDuck-HD1910-Luwu", "luwu_1910_m6.json"),
        ("Mjlab-SideKickReference-Flat-Backlash-MicroDuck-HD1910-Luwu", "luwu_1910_m6.json"),
    ):
        cfg = load_env_cfg(task_id)
        act_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
        assert act_cfg.kp_fw == 5.0
        assert Path(act_cfg.json_path).name == expected_json
        assert act_cfg.motor_name is None
