"""Cfg invariants for the standing head-reversal (swivel) env.

These lock the two things that silently break the gesture: the head_yaw
command running past the joint's soft limit (which turns the task into a
tug-of-war with `dof_pos_limits`), and the twist command drifting away from
"standing" — which would re-enable the gait rewards and make this the walking
env again.
"""

import mujoco
import pytest

from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROBOT_CFG
from mjlab_microduck.tasks.microduck_swivel_env_cfg import (
    make_microduck_swivel_env_cfg,
    MicroduckSwivelRlCfg,
    REL_STANDING_ENVS,
    SWIVEL_HEAD_YAW_MAX,
    SWIVEL_TWIST_RANGES,
)

# 0.9 in MICRODUCK_WALK_ROBOT_CFG; asserted explicitly below rather than
# imported, so a change to the robot cfg trips the test instead of sliding
# through.
_SOFT_LIMIT_FACTOR = 0.9


def _head_yaw_range_from_model() -> tuple[float, float]:
    """(lo, hi) of head_yaw straight out of the MJCF the env actually loads."""
    model = MICRODUCK_WALK_ROBOT_CFG.spec_fn().compile()
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "head_yaw")
    assert jid >= 0, "head_yaw joint not found on the walk model"
    lo, hi = model.jnt_range[jid]
    return float(lo), float(hi)


def _final_head_pose_stage(cfg):
    stages = cfg.curriculum["head_pose_range"].params["range_stages"]
    return max(stages, key=lambda s: s["step"])


def test_head_yaw_command_stays_inside_the_soft_limit():
    """The gesture must fit inside the soft limit, or dof_pos_limits fights it.

    This is the assertion that guards the whole design: a model revision that
    narrows head_yaw silently turns the commanded 149° into a joint slammed
    against its limit, paying the -1.0 dof_pos_limits cost every step.
    """
    lo, hi = _head_yaw_range_from_model()
    assert MICRODUCK_WALK_ROBOT_CFG.articulation.soft_joint_pos_limit_factor == (
        _SOFT_LIMIT_FACTOR
    )
    # HOME head_yaw is 0 and the range is symmetric, so the soft limit is just
    # the factor times the half-range.
    mean = 0.5 * (lo + hi)
    soft_hi = mean + 0.5 * (hi - lo) * _SOFT_LIMIT_FACTOR
    assert SWIVEL_HEAD_YAW_MAX < soft_hi, (
        f"commanded head_yaw {SWIVEL_HEAD_YAW_MAX} exceeds the soft limit "
        f"{soft_hi:.3f} — dof_pos_limits will charge the gesture every step"
    )
    # And it must actually be a reversal, not a glance: >120°.
    assert SWIVEL_HEAD_YAW_MAX > 2.09


def test_curriculum_ends_at_the_full_gesture():
    cfg = make_microduck_swivel_env_cfg()
    final = _final_head_pose_stage(cfg)
    head_yaw_lo, head_yaw_hi = final["ranges"][2]  # [neck_pitch, head_pitch, head_yaw, head_roll]
    assert head_yaw_hi == pytest.approx(SWIVEL_HEAD_YAW_MAX)
    assert head_yaw_lo == pytest.approx(-SWIVEL_HEAD_YAW_MAX)


def test_curriculum_stages_widen_head_yaw_monotonically():
    """A non-monotonic stage list would shrink the command mid-training."""
    cfg = make_microduck_swivel_env_cfg()
    stages = sorted(
        cfg.curriculum["head_pose_range"].params["range_stages"],
        key=lambda s: s["step"],
    )
    yaws = [s["ranges"][2][1] for s in stages]
    assert yaws == sorted(yaws), f"head_yaw range is not monotonic: {yaws}"
    assert stages[0]["step"] == 0, "no stage at step 0 → undefined initial range"


def test_early_curriculum_matches_the_velocity_schedule():
    """Stages up to the velocity env's ceiling must be its stages, verbatim.

    The walker validated that early schedule; this env only appends to it.
    """
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
        make_microduck_velocity_env_cfg,
    )

    vel = make_microduck_velocity_env_cfg().curriculum["head_pose_range"].params[
        "range_stages"
    ]
    swiv = make_microduck_swivel_env_cfg().curriculum["head_pose_range"].params[
        "range_stages"
    ]
    assert swiv[: len(vel)] == vel
    assert len(swiv) > len(vel), "swivel adds no new stages — gesture unreachable"


def test_env_stands_rather_than_walks():
    cfg = make_microduck_swivel_env_cfg()
    twist = cfg.commands["twist"]
    assert twist.rel_standing_envs == REL_STANDING_ENVS
    assert twist.rel_standing_envs >= 0.5, "most envs must get the zero command"
    # Turn-in-place is the walker's bucket; this env never steps round.
    assert twist.rel_turn_in_place_envs == 0.0
    # Residual twist stays small but NON-ZERO, so the twist obs neurons live.
    for rng in (twist.ranges.lin_vel_x, twist.ranges.lin_vel_y, twist.ranges.ang_vel_z):
        assert 0.0 < max(abs(rng[0]), abs(rng[1])) <= 0.5


def test_standing_curriculum_is_removed():
    """The velocity env ramps rel_standing_envs; left in, it overwrites ours."""
    cfg = make_microduck_swivel_env_cfg()
    assert "standing_envs" not in cfg.curriculum


def test_zero_head_command_is_explicitly_trained():
    """Head-at-HOME is the deployment idle state; uniform sampling never hits it."""
    cfg = make_microduck_swivel_env_cfg()
    assert cfg.commands["head_pose"].zero_command_prob > 0.0


def test_head_tracking_is_the_dominant_task_reward():
    cfg = make_microduck_swivel_env_cfg()
    head = cfg.rewards["head_pose_tracking"].weight
    assert head > 0.0
    # It must outweigh the stand-still terms it necessarily disturbs, otherwise
    # the policy converges to "ignore the command and hold still".
    assert head > cfg.rewards["track_linear_velocity"].weight
    assert head > cfg.rewards["upright"].weight


def test_pose_reward_still_excludes_the_neck():
    """If the neck re-enters `pose`, it pulls the head to HOME against the command."""
    cfg = make_microduck_swivel_env_cfg()
    patterns = cfg.rewards["pose"].params["asset_cfg"].joint_names
    assert any("neck" in p and "head" in p for p in patterns), patterns


def test_penalty_weight_signs():
    """AGENTS.md: mjlab-base costs (>=0) take negative weights."""
    cfg = make_microduck_swivel_env_cfg()
    for name in ("dof_pos_limits", "action_rate_l2", "foot_slip"):
        if name in cfg.rewards:
            assert cfg.rewards[name].weight <= 0.0, name


def test_experiment_name_is_distinct():
    assert MicroduckSwivelRlCfg.experiment_name == "swivel"
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg

    assert MicroduckSwivelRlCfg.experiment_name != MicroduckRlCfg.experiment_name
    # deepcopy, not aliasing — mutating one must not touch the other.
    assert MicroduckRlCfg.experiment_name == "velocity"


def test_task_is_registered_with_a_backlash_twin():
    import mjlab_microduck.tasks  # noqa: F401  (registers on import)
    from mjlab.tasks.registry import list_tasks

    ids = set(list_tasks())
    assert "Mjlab-Swivel-Flat-MicroDuck" in ids
    # AGENTS.md: the backlash twin must mirror the base task's robot model.
    assert "Mjlab-Swivel-Flat-Backlash-MicroDuck" in ids


def test_swivel_does_not_corrupt_the_velocity_cfg():
    """Swivel mutates commands["twist"].ranges in place — a documented footgun.

    The velocity factory deepcopies the twist cfg precisely because
    standup/ground_pick once zeroed shared ranges. Swivel is a new mutator of
    that object, so pin the isolation in both construction orders.
    """
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
        make_microduck_velocity_env_cfg,
    )

    # swivel first, then velocity
    make_microduck_swivel_env_cfg()
    vel = make_microduck_velocity_env_cfg()
    assert vel.commands["twist"].ranges.lin_vel_x == (-0.4, 0.4)
    assert vel.commands["twist"].rel_standing_envs == 0.02
    assert vel.commands["twist"].rel_turn_in_place_envs > 0.0

    # velocity first, then swivel — velocity must still be untouched after
    vel2 = make_microduck_velocity_env_cfg()
    swiv = make_microduck_swivel_env_cfg()
    assert vel2.commands["twist"].ranges.lin_vel_x == (-0.4, 0.4)
    assert swiv.commands["twist"].ranges.lin_vel_x == SWIVEL_TWIST_RANGES["lin_vel_x"]
    assert vel2.commands["twist"] is not swiv.commands["twist"]
    assert vel2.commands["twist"].ranges is not swiv.commands["twist"].ranges
    # and the velocity head curriculum must not have grown swivel's stages
    assert len(vel2.curriculum["head_pose_range"].params["range_stages"]) == 5
