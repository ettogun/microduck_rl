"""Cfg invariants for the taunt (cocky shuffle) envs.

The style rewards here are guesses, but the STRUCTURE around them is not: the
sway must stay a target rather than a maximand, the do-nothing basin must stay
unprofitable, and nothing may pull the head back to HOME while the style terms
push it elsewhere.
"""

import math
import pytest

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_taunt_env_cfg import (
    make_microduck_taunt_env_cfg,
    MicroduckTauntStareRlCfg,
    MicroduckTauntGrooveRlCfg,
    MicroduckTauntStrutRlCfg,
    SWAY_WEIGHT,
    SWAGGER_ROLL_DELTA,
    VARIANTS,
)

ALL = ("stare", "groove", "strut")
FOOT_HALF_SPACING = 0.0407      # measured off the walk model


@pytest.mark.parametrize("v", ALL)
def test_dance_is_an_oscillating_velocity_command(v):
    cfg = make_microduck_taunt_env_cfg(v)
    tw = cfg.commands["twist"]
    assert isinstance(tw, microduck_mdp.OscillatingVelocityCommandCfg)
    assert tw.amplitude > 0.0
    lo, hi = tw.freq_range
    assert 0.3 <= lo <= hi <= 2.0, "sway frequency outside anything danceable"


@pytest.mark.parametrize("v", ALL)
def test_it_always_dances(v):
    """rel_standing_envs > 0 would zero the command for some envs, and the
    velocity env's standing curriculum would raise it back on the first tick."""
    cfg = make_microduck_taunt_env_cfg(v)
    assert cfg.commands["twist"].rel_standing_envs == 0.0
    assert cfg.commands["twist"].rel_turn_in_place_envs == 0.0
    assert "standing_envs" not in cfg.curriculum


@pytest.mark.parametrize("v", ALL)
def test_nothing_fights_the_style_terms_for_the_head(v):
    """head_pose_tracking pulls the neck to the command; head_pose_bias charges
    a standing head offset as droop. Both oppose swagger/bob by construction."""
    cfg = make_microduck_taunt_env_cfg(v)
    assert cfg.rewards["head_pose_tracking"].weight == 0.0
    assert cfg.rewards["head_pose_bias"].weight == 0.0
    assert "head_pose_bias_weight" not in cfg.curriculum
    # the pose reward must still exclude the neck (inherited from velocity)
    pats = cfg.rewards["pose"].params["asset_cfg"].joint_names
    assert any("neck" in p and "head" in p for p in pats), pats


@pytest.mark.parametrize("v", ALL)
def test_do_nothing_is_unprofitable(v):
    """The style terms pay a robot that stands perfectly still. That is only
    safe while they are worth strictly less than the sway they would forfeit."""
    cfg = make_microduck_taunt_env_cfg(v)
    style = sum(
        cfg.rewards[k].weight
        for k in ("head_world_still", "swagger_pose", "head_bob")
        if k in cfg.rewards
    )
    assert style < cfg.rewards["track_linear_velocity"].weight, (
        f"{v}: style mass {style} >= sway {cfg.rewards['track_linear_velocity'].weight} "
        "— standing still and posing may beat dancing"
    )


@pytest.mark.parametrize("v", ALL)
def test_sway_is_a_target_not_a_maximand(v):
    """track_linear_velocity is a Gaussian ON the command, so overshooting is
    punished. A positive weight on a maximised speed term would instead reward
    falling sideways as hard as possible."""
    cfg = make_microduck_taunt_env_cfg(v)
    assert cfg.rewards["track_linear_velocity"].weight == SWAY_WEIGHT > 0.0
    assert cfg.rewards["track_angular_velocity"].weight > 0.0   # don't spin


def test_variant_amplitudes_bracket_the_stance():
    """The design intent: stare/groove stay inside the foot stance, strut does
    not. If a refactor collapses that distinction the three runs stop being an
    experiment and become three copies of the same run."""
    def disp(v):
        c = VARIANTS[v]
        return c["amplitude"] / (2 * math.pi * c["freq"])
    assert disp("stare") < FOOT_HALF_SPACING
    assert disp("groove") < FOOT_HALF_SPACING
    assert disp("strut") > FOOT_HALF_SPACING


def test_swagger_roll_is_mechanically_reachable():
    """head_roll's XML range is +/-0.436 rad; a target outside it would park the
    joint on its limit and pay dof_pos_limits forever."""
    assert abs(SWAGGER_ROLL_DELTA) < 0.436 * 0.9


@pytest.mark.parametrize("v", ALL)
def test_penalty_signs(v):
    cfg = make_microduck_taunt_env_cfg(v)
    for name in ("dof_pos_limits", "action_rate_l2", "foot_slip", "body_ang_vel"):
        if name in cfg.rewards:
            assert cfg.rewards[name].weight <= 0.0, name
    for name in ("head_world_still", "swagger_pose", "head_bob"):
        if name in cfg.rewards:
            assert cfg.rewards[name].weight > 0.0, name


def test_variants_are_actually_different():
    stare = make_microduck_taunt_env_cfg("stare").rewards
    groove = make_microduck_taunt_env_cfg("groove").rewards
    assert "head_world_still" in stare and "head_world_still" not in groove
    assert "head_bob" in groove and "head_bob" not in stare


def test_experiment_names_are_distinct():
    names = {
        MicroduckTauntStareRlCfg.experiment_name,
        MicroduckTauntGrooveRlCfg.experiment_name,
        MicroduckTauntStrutRlCfg.experiment_name,
    }
    assert len(names) == 3, names
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg
    assert MicroduckRlCfg.experiment_name == "velocity"   # deepcopy, not aliased


def test_tasks_registered():
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.tasks.registry import list_tasks
    ids = set(list_tasks())
    for v in ALL:
        assert f"Mjlab-Taunt-{v.capitalize()}-MicroDuck" in ids


def test_taunt_does_not_corrupt_the_velocity_cfg():
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
        make_microduck_velocity_env_cfg,
    )
    make_microduck_taunt_env_cfg("strut")
    vel = make_microduck_velocity_env_cfg()
    assert vel.commands["twist"].ranges.lin_vel_y == (-0.3, 0.3)
    assert vel.rewards["head_pose_tracking"].weight == 2.0
    assert "head_pose_bias_weight" in vel.curriculum
