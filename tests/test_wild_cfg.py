"""Cfg invariants for the wild (big-motion taunt) and hop envs.

These envs exist because the taunt family converged to a gentle bob. The
measured causes were: targets too small, a tracking Gaussian std WIDER than the
amplitude it tracked (so a motionless joint already banked most of the reward),
and a 10x action_rate ramp that peaked exactly as the skill was forming. Every
test below locks one of those three doors, plus the gate that makes a hop a hop.
"""

import math
import pytest

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_wild_env_cfg import (
    make_microduck_wild_env_cfg,
    _amp_for,
    SWAY_WEIGHT,
    VARIANTS,
)
from mjlab_microduck.tasks.microduck_hop_env_cfg import (
    make_microduck_hop_env_cfg,
    HOP_VX_RANGE,
    PLACE_VX_RANGE,
    MAX_FLIGHT_S,
    POSITION_FREE_RADIUS,
    AIRBORNE_STAGES,
)

ALL = ("step", "nodyaw", "nodroll", "chaos", "shuffle")
HOPS = ("fwd", "place")
FOOT_HALF_SPACING = 0.0407      # measured off the walk model
NUM_STEPS_PER_ENV = 24

# Mechanical limits, measured off scene.xml. A target outside these is a
# command the servo physically cannot reach, which reads as a stalled joint.
JOINT_SPAN_RAD = {
    "hip_yaw": math.radians(25.0),    # [-25, +30] deg -> +/-25 is the safe half
    "hip_roll": math.radians(22.0),   # [-22, +22] deg
}


# ── The three causes of "boring" ─────────────────────────────────────────────

@pytest.mark.parametrize("v", ALL)
def test_tracking_std_is_well_under_its_amplitude(v):
    """The original bug: head_bob had std 0.30 against amp 0.20, so a MOTIONLESS
    head scored exp(-(0.2/0.3)^2) = 0.64 and there was nothing to win by moving.
    Every phase-locked tracking term here must pay a still joint under 15%."""
    cfg = make_microduck_wild_env_cfg(v)
    checked = 0
    for name, amp_key, std_key in (
        ("head_nod", "head_amp", "std"),
        ("leg_swivel", "amp", "std"),
        ("head_bob", "pitch_amp", "std"),
    ):
        if name not in cfg.rewards:
            continue
        p = cfg.rewards[name].params
        amp, std = p[amp_key], p[std_key]
        do_nothing = math.exp(-((amp / std) ** 2))
        assert do_nothing < 0.15, (
            f"{v}/{name}: a motionless joint scores {do_nothing:.2f} of max "
            f"(amp={amp}, std={std}) — this is the taunt bug again"
        )
        checked += 1
    assert checked > 0, f"{v} has no phase-locked style term to check"


@pytest.mark.parametrize("v", ALL)
def test_action_rate_arrives_late_and_stays_mild(v):
    """The taunt ramped action_rate to -1.0 by iter 1500 and converged at ~1250,
    so the motion tax peaked while the skill was still forming. AGENTS.md:
    introduce smoothness AFTER skill discovery."""
    cfg = make_microduck_wild_env_cfg(v)
    stages = cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert stages[0]["step"] == 0
    assert abs(stages[0]["weight"]) <= 0.05, "starts too heavy to explore under"
    assert all(abs(s["weight"]) <= 0.2 for s in stages), "ends heavier than the taunt-fix cap"
    # nothing may bite before the skill has had time to appear
    for s in stages[1:]:
        assert s["step"] >= 1500 * NUM_STEPS_PER_ENV


@pytest.mark.parametrize("v", ALL)
def test_motion_blockers_stay_low(v):
    """body_ang_vel and angular_momentum price exactly what a big motion needs."""
    cfg = make_microduck_wild_env_cfg(v)
    assert abs(cfg.rewards["body_ang_vel"].weight) <= 0.01
    assert abs(cfg.rewards["angular_momentum"].weight) <= 0.005


# ── Structure carried over from the taunt ────────────────────────────────────

@pytest.mark.parametrize("v", ALL)
def test_dance_is_an_oscillating_velocity_command(v):
    cfg = make_microduck_wild_env_cfg(v)
    tw = cfg.commands["twist"]
    assert isinstance(tw, microduck_mdp.OscillatingVelocityCommandCfg)
    assert tw.amplitude > 0.0
    lo, hi = tw.freq_range
    assert 0.3 <= lo <= hi <= 2.0


@pytest.mark.parametrize("v", ALL)
def test_it_always_dances(v):
    cfg = make_microduck_wild_env_cfg(v)
    assert cfg.commands["twist"].rel_standing_envs == 0.0
    assert cfg.commands["twist"].rel_turn_in_place_envs == 0.0
    assert "standing_envs" not in cfg.curriculum


@pytest.mark.parametrize("v", ALL)
def test_nothing_fights_the_style_terms_for_the_head(v):
    cfg = make_microduck_wild_env_cfg(v)
    assert cfg.rewards["head_pose_tracking"].weight == 0.0
    assert cfg.rewards["head_pose_bias"].weight == 0.0
    assert "head_pose_bias_weight" not in cfg.curriculum


@pytest.mark.parametrize("v", ALL)
def test_penalties_keep_their_sign(v):
    """AGENTS.md's infallible check, at cfg level: mjlab cost functions take a
    NEGATIVE weight. A positive one double-negates into a reward for the
    violation and the policy farms it."""
    cfg = make_microduck_wild_env_cfg(v)
    for name in ("action_rate_l2", "body_ang_vel", "angular_momentum",
                 "foot_slip", "self_collisions", "dof_pos_limits"):
        assert cfg.rewards[name].weight <= 0.0, f"{v}/{name} has a positive weight"


@pytest.mark.parametrize("v", ALL)
def test_style_terms_stay_under_the_sway(v):
    """The do-nothing hazard: standing still and waggling must forfeit more than
    it gains, so the style stack must not out-earn the sway it decorates."""
    cfg = make_microduck_wild_env_cfg(v)
    style = sum(cfg.rewards[n].weight
                for n in ("head_nod", "head_bob", "leg_swivel") if n in cfg.rewards)
    assert style < SWAY_WEIGHT + cfg.rewards["air_time"].weight


# ── The thing that makes stepping non-optional ───────────────────────────────

def test_step_and_chaos_command_a_sway_outside_the_stance():
    """A CoM shift inside +/-4.1 cm is satisfiable by leaning, and the taunt
    proved the policy will lean rather than step whenever leaning is allowed."""
    for v in ("step", "chaos"):
        d = VARIANTS[v]
        assert d["disp_cm"] / 100.0 > FOOT_HALF_SPACING, (
            f"{v} sway stays inside the stance — it will lean, not step"
        )


def test_swivel_targets_are_inside_mechanical_range():
    for v in ALL:
        sw = VARIANTS[v]["swivel"]
        if sw is None:
            continue
        joint, amp, _std, _w = sw
        assert amp <= JOINT_SPAN_RAD[joint], (
            f"{v}: {joint} target {amp} rad exceeds its mechanical half-range"
        )


def test_amp_for_matches_the_displacement_formula():
    """disp = amplitude / (2*pi*f) is the whole reason these numbers were picked."""
    for disp, f in ((6.0, 0.8), (2.5, 0.8), (8.0, 0.7)):
        amp = _amp_for(disp, f)
        assert math.isclose(amp / (2 * math.pi * f), disp / 100.0, rel_tol=1e-9)


# ── Hop ──────────────────────────────────────────────────────────────────────

def test_hop_pays_for_flight_distance_not_hang_time():
    """hop_flight is a discovery aid; hop_progress is the task. If hanging paid
    more than travelling, the policy would learn to launch and stall."""
    cfg = make_microduck_hop_env_cfg("fwd")
    assert cfg.rewards["hop_progress"].weight > cfg.rewards["hop_flight"].weight
    assert cfg.rewards["hop_flight"].params["max_flight_s"] == MAX_FLIGHT_S


def test_hop_progress_is_gated_on_being_upright():
    """Without this, a forward DIVE is airborne, moving forward, and cheap."""
    cfg = make_microduck_hop_env_cfg("fwd")
    assert cfg.rewards["hop_progress"].params["upright_min"] >= 0.5


def test_hop_progress_is_capped_per_step():
    """AGENTS.md: no jackpots. An uncapped delta lets one ballistic hurl bank
    an unbounded payout, which buys arbitrary violence."""
    cfg = make_microduck_hop_env_cfg("fwd")
    assert 0.0 < cfg.rewards["hop_progress"].params["max_step_gain"] <= 0.05


def test_hop_always_commands_forward_motion():
    cfg = make_microduck_hop_env_cfg("fwd")
    assert HOP_VX_RANGE[0] > 0.0, "a zero vx sample would train standing"
    assert cfg.commands["twist"].rel_standing_envs == 0.0
    # the unused slots stay non-zero so their input neurons stay alive
    assert cfg.commands["twist"].ranges.lin_vel_y != (0.0, 0.0)
    assert cfg.commands["twist"].ranges.ang_vel_z != (0.0, 0.0)


def test_hop_keeps_motion_blockers_low():
    cfg = make_microduck_hop_env_cfg("fwd")
    assert abs(cfg.rewards["body_ang_vel"].weight) <= 0.01
    assert abs(cfg.rewards["angular_momentum"].weight) <= 0.005


def test_hop_penalties_keep_their_sign():
    cfg = make_microduck_hop_env_cfg("fwd")
    for name in ("action_rate_l2", "body_ang_vel", "angular_momentum",
                 "foot_slip", "self_collisions", "dof_pos_limits"):
        assert cfg.rewards[name].weight <= 0.0


# ── Shared with every other env in the repo ──────────────────────────────────

@pytest.mark.parametrize(
    "make,arg",
    [(make_microduck_wild_env_cfg, v) for v in ALL]
    + [(lambda _v=None: make_microduck_hop_env_cfg("fwd"), None),
       (lambda _v=None: make_microduck_hop_env_cfg("place"), None)],
)
def test_bam_friction_event_is_registered(make, arg):
    """Under BAM, dof_frictionloss is zeroed and friction is the actuator's;
    this startup event is what registers the per-world fields."""
    cfg = make(arg) if arg is not None else make()
    assert "expand_bam_friction_fields" in cfg.events


# ── shuffle: nodyaw, pinned ──────────────────────────────────────────────────

def test_shuffle_holds_heading_and_position():
    """The ask: same movement as nodyaw, but facing forward and staying put."""
    cfg = make_microduck_wild_env_cfg("shuffle")
    assert cfg.rewards["heading_hold"].weight > 0.0
    assert cfg.rewards["position_hold"].weight < 0.0, "drift cost must be negative"


def test_shuffle_keeps_nodyaws_actual_movement():
    """It is nodyaw plus pinning — not a retune. If the style params drift apart
    the comparison is meaningless and the movement the user approved is gone."""
    a, b = VARIANTS["nodyaw"], VARIANTS["shuffle"]
    for k in ("disp_cm", "freq", "nod", "swivel", "air_time", "swing_height"):
        assert a[k] == b[k], f"shuffle diverged from nodyaw on {k}"


def test_position_hold_free_radius_clears_the_sway():
    """If the free radius were inside the sway amplitude, this term would fight
    the dance instead of just containing drift."""
    d = VARIANTS["shuffle"]
    sway_m = d["disp_cm"] / 100.0
    assert cfg_free_radius() > sway_m * 1.5


def cfg_free_radius() -> float:
    cfg = make_microduck_wild_env_cfg("shuffle")
    return cfg.rewards["position_hold"].params["free_radius"]


def test_only_shuffle_is_pinned():
    """nodroll is approved as-is; pinning it would change what the user signed
    off on, and step/chaos are supposed to travel."""
    for v in ("step", "nodyaw", "nodroll", "chaos"):
        cfg = make_microduck_wild_env_cfg(v)
        assert "heading_hold" not in cfg.rewards
        assert "position_hold" not in cfg.rewards


# ── hop v2: the reverse curriculum ───────────────────────────────────────────

@pytest.mark.parametrize("v", HOPS)
def test_hop_spawns_airborne_and_weans_off_it(v):
    """The fix for run 1: a walking policy never experiences flight, so it has
    no gradient toward a takeoff. Hand it the state, then take it away."""
    cfg = make_microduck_hop_env_cfg(v)
    ev = cfg.events["reset_airborne"]
    stages = ev.params["fraction_stages"]
    assert stages[0]["fraction"] > 0.0, "no airborne spawns = run 1 again"
    assert stages[-1]["fraction"] == 0.0, "must wean off, or it never earns takeoff"
    fracs = [s["fraction"] for s in stages]
    assert fracs == sorted(fracs, reverse=True), "fraction must decay monotonically"
    steps = [s["step"] for s in stages]
    assert steps == sorted(steps)
    assert ev.params["vz_range"][0] > 0.0, "must spawn RISING, not just high"


def test_hop_place_spawns_without_forward_velocity():
    assert make_microduck_hop_env_cfg("place").events["reset_airborne"].params["vx_range"] == (0.0, 0.0)


def test_hop_fwd_spawns_with_forward_velocity():
    lo, hi = make_microduck_hop_env_cfg("fwd").events["reset_airborne"].params["vx_range"]
    assert lo > 0.0 and hi >= lo


def test_hop_place_is_pinned_and_has_no_distance_term():
    """In place, flight time pays the same wherever it lands, so without a
    position cost it bunny-hops across the floor at full reward."""
    cfg = make_microduck_hop_env_cfg("place")
    assert "hop_progress" not in cfg.rewards
    assert cfg.rewards["position_hold"].weight < 0.0
    assert cfg.rewards["position_hold"].params["free_radius"] == POSITION_FREE_RADIUS
    assert cfg.rewards["hop_flight"].weight > 0.0


def test_hop_place_still_keeps_its_command_slots_alive():
    """AGENTS.md: a command input that is never non-zero has dead weights."""
    lo, hi = PLACE_VX_RANGE
    assert lo < 0.0 < hi
    cfg = make_microduck_hop_env_cfg("place")
    assert cfg.commands["twist"].ranges.lin_vel_x == PLACE_VX_RANGE


def test_airborne_curriculum_finishes_before_the_run_does():
    """Weaning must complete with training left over, or the last policy the run
    produces has never had to take off on its own."""
    assert AIRBORNE_STAGES[-1]["step"] <= 2400 * NUM_STEPS_PER_ENV


# ── Regressions from round 2 ─────────────────────────────────────────────────

def test_heading_hold_std_spans_the_drift_it_must_correct():
    """Round 2 shipped std=0.35 against a MEASURED 70 deg drift, which scores
    exp(-(1.22/0.35)^2) ~= 5e-6: past ~45 deg the gradient is dead and the
    policy can never steer back. heading_hold topped out at 0.23 of max. A
    tracking std must span the error actually made, not the error wished for."""
    cfg = make_microduck_wild_env_cfg("shuffle")
    std = cfg.rewards["heading_hold"].params["std"]
    worst_drift = math.radians(70.0)          # measured over 12 s, 64 envs
    assert math.exp(-(worst_drift ** 2) / std ** 2) > 0.15, (
        f"std={std} leaves no gradient at the drift this policy actually makes"
    )


def test_forward_progress_is_heading_invariant():
    """reset_base randomises spawn yaw over the full circle, so a WORLD-axis
    delta is a random projection of the robot's motion: it averages to ~zero and
    can go negative. Round 2's hop-fwd logged hop_progress = -0.006 while really
    travelling 2.74 m in 12 s. The term must read body-frame forward."""
    import inspect
    src = inspect.getsource(microduck_mdp.airborne_forward_progress)
    assert "root_link_lin_vel_b" in src, "must integrate BODY-frame forward velocity"
    assert "root_link_pos_w[:, 0]" not in src, "world-x is not 'forward' under yaw randomisation"
