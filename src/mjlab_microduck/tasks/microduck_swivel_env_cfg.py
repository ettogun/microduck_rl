"""Microduck SWIVEL env — the standing head reversal ("the creepy look-behind").

Feet planted, the robot turns its head until it is looking backwards over its
own shoulder, holds the stare, and comes back. NO stepping: this is the
standing half of the gaze-locked pivot idea (see
docs/superpowers/specs/2026-08-28-gaze-locked-pivot-design.md) — the cheap test
of whether the effect reads as uncanny before committing to the stepping
version, which is a much larger build.

WHY THIS IS A SMALL DELTA ON THE VELOCITY RECIPE, NOT A NEW ENV
  The velocity env already does almost all of this. It commands a 4D head pose
  and tracks it (head_pose_tracking); it EXCLUDES neck/head joints from the
  `pose` reward, so nothing pulls the head back to HOME while the command pulls
  it away; and every gait term (air_time / foot_clearance / foot_swing_height /
  foot_slip) is gated behind command_threshold=0.01, so a near-zero twist
  command switches them off by itself. Better still, `track_linear_velocity`
  and `track_angular_velocity` are NOT gated — at a zero command they pay for
  holding still, which is exactly the "feet planted" objective. No new reward
  term is needed for it.

  The ONLY thing the velocity recipe cannot do is the gesture itself: its
  head_yaw curriculum stops at ±1.40 rad (80°). This env is that recipe with
  the twist command mostly zeroed and the head_yaw range carried out to
  ±2.60 rad (149°).

MEASURED PHYSICS (probes on scene_walk.xml, 2026-08-28; full table in the spec)
  • head_yaw travel is ±170° in the MJCF, ±153° at
    soft_joint_pos_limit_factor=0.9. In mjlab the soft limits do NOT clamp
    actions — they only feed the `dof_pos_limits` penalty (weight -1.0 in the
    base velocity cfg) and reset events. SWIVEL_HEAD_YAW_MAX below therefore
    sits just INSIDE the soft limit, so a well-tracked command costs zero
    limit penalty, with ~4° of margin — more than encoder-bias DR (0.015 rad)
    plus backlash (0.017 rad) can eat.
  • The head_yaw axis is exactly vertical at HOME ((0,0,1)), so the gesture is
    pure pan: no roll/pitch coupling to fight.
  • A full reversal moves the whole-body CoM 7.4 mm REARWARD (≤3.7 mm lateral)
    against a ±40.7 mm foot half-spacing. Small — but rearward, and a robot
    with no ankle strategy topples backwards on it. That is the actual thing
    the policy has to learn here.
  • Body yaw reaction to the slew is ≤0.3°: the head's rotational INERTIA is
    small even at 38% of body mass. Reaction torque is NOT the difficulty, and
    no anti-reaction reward term is warranted.
  • Slew ceiling measured ~9 rad/s with a trivial ankle PD (4.5 rad/s with no
    balance controller at all — that lower number is a property of the probe's
    controller, not of the robot). The gesture needs <1 rad/s. There is
    therefore deliberately NO head-rate cap in this env: the dramatic pacing is
    the RUNTIME's choice (it ramps the command), not the policy's. A policy
    trained on step commands tracks a slow ramp trivially — the instantaneous
    error is simply smaller.

DEPLOYMENT
  Obs/action layout is the unified 61D contract, unchanged, so the runtime can
  hard-swap this ONNX against walk/stand. The gesture is produced by ramping
  head_pose[2] (head_yaw) from 0 to ±SWIVEL_HEAD_YAW_MAX over a couple of
  seconds and holding, then ramping back. The twist slot stays zero.
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlModelCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)

# ── Task constants ────────────────────────────────────────────────────────────
# Max commanded head_yaw delta from HOME (HOME head_yaw = 0). 2.60 rad = 149°,
# just inside the ±2.670 rad soft limit. Do NOT raise this past the soft limit
# without also handling `dof_pos_limits`, which starts charging beyond it.
SWIVEL_HEAD_YAW_MAX = 2.60

# The deployment case is "standing still, head commanded" — so most envs get an
# exactly-zero twist command. The remaining fraction keeps small non-zero twist
# so the twist input neurons stay alive (the dead-weights rule) and the policy
# stays able to shuffle slightly rather than being brittle to any base motion.
REL_STANDING_ENVS = 0.75
SWIVEL_TWIST_RANGES = {
    "lin_vel_x": (-0.15, 0.15),
    "lin_vel_y": (-0.10, 0.10),
    "ang_vel_z": (-0.40, 0.40),
}

# Explicit exact-zero head command bucket. Uniform sampling essentially never
# produces "head exactly at HOME", which is the deployment IDLE state (robot
# standing, looking straight ahead). AGENTS.md: zero-command behaviour must be
# trained explicitly.
HEAD_ZERO_COMMAND_PROB = 0.15

# head_pose_tracking is THE task here, not one objective among many. With the
# twist command at zero, air_time (3.0) drops out of the positive reward mass,
# so the stack goes ~12 → ~9; bumping the head term 2.0 → 3.0 gives the gesture
# clear priority over the stand-still terms it necessarily disturbs (moving a
# head that is 38% of body mass DOES perturb `upright` and
# `track_linear_velocity`, and the policy must be paid to do it anyway).
HEAD_POSE_TRACKING_WEIGHT = 3.0


def make_microduck_swivel_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Standing head-reversal env: the velocity recipe, standing, wide head yaw."""

    # Proven walking recipe carries in DR / obs / noise / delays / NaN guards.
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    # ── Stand still ───────────────────────────────────────────────────────────
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = SWIVEL_TWIST_RANGES["lin_vel_x"]
    twist.ranges.lin_vel_y = SWIVEL_TWIST_RANGES["lin_vel_y"]
    twist.ranges.ang_vel_z = SWIVEL_TWIST_RANGES["ang_vel_z"]
    twist.rel_standing_envs = REL_STANDING_ENVS
    # Turn-in-place practice belongs to the walker; this env never steps round.
    twist.rel_turn_in_place_envs = 0.0

    # The velocity env ramps rel_standing_envs on a curriculum (small → larger).
    # That would overwrite REL_STANDING_ENVS on the first curriculum tick, so
    # drop it: standing is not a curriculum here, it is the task.
    cfg.curriculum.pop("standing_envs", None)

    # ── The gesture ───────────────────────────────────────────────────────────
    cfg.commands["head_pose"].zero_command_prob = HEAD_ZERO_COMMAND_PROB
    cfg.rewards["head_pose_tracking"].weight = HEAD_POSE_TRACKING_WEIGHT

    # Extend the head_pose range curriculum past the velocity env's ±1.40 rad
    # head_yaw ceiling, in the same discretized-stage style (reward_weight and
    # pose_command_range_curriculum are STEP functions, not interpolations).
    # Stages 0-2000 are the velocity env's, verbatim, so the early schedule the
    # walker validated is unchanged; 2500+ is the new territory. Only head_yaw
    # moves — the other three neck/head joints stay at their velocity finals.
    _Y = SWIVEL_HEAD_YAW_MAX
    cfg.curriculum["head_pose_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,
        params={
            "command_name": "head_pose",
            "range_stages": [
                # step,               (neck_pitch),   (head_pitch),   (head_yaw),     (head_roll)
                {"step": 0,         "ranges": ((-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015))},
                {"step": 500 * 24,  "ranges": ((-0.17, 0.17), (-0.17, 0.17), (-0.21, 0.21), (-0.047, 0.047))},
                {"step": 1000 * 24, "ranges": ((-0.39, 0.39), (-0.39, 0.39), (-0.49, 0.49), (-0.11, 0.11))},
                {"step": 1500 * 24, "ranges": ((-0.72, 0.72), (-0.72, 0.72), (-0.91, 0.91), (-0.20, 0.20))},
                {"step": 2000 * 24, "ranges": ((-1.10, 1.10), (-1.10, 1.10), (-1.40, 1.40), (-0.31, 0.31))},
                # New territory: carry head_yaw alone out to the soft limit.
                {"step": 2500 * 24, "ranges": ((-1.10, 1.10), (-1.10, 1.10), (-1.80, 1.80), (-0.31, 0.31))},
                {"step": 3000 * 24, "ranges": ((-1.10, 1.10), (-1.10, 1.10), (-2.20, 2.20), (-0.31, 0.31))},
                {"step": 3500 * 24, "ranges": ((-1.10, 1.10), (-1.10, 1.10), (-_Y, _Y),     (-0.31, 0.31))},
            ],
        },
    )

    return cfg


MicroduckSwivelRlCfg = deepcopy(MicroduckRlCfg)
MicroduckSwivelRlCfg.experiment_name = "swivel"
MicroduckSwivelRlCfg.run_name = "swivel"
