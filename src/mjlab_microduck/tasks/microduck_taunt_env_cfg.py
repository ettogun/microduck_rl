"""Microduck TAUNT env — the cocky side-to-side shuffle.

Three variants of one idea: the robot shuffles left-right in place with
attitude. Registered as three tasks so they can be trained in parallel and
compared, because "cocky" is not measurable and the only real test is watching
three of them and picking the one that looks best.

WHY THIS ONE IS DIFFERENT FROM EVERY OTHER ENV HERE
  Every other task in this repo optimises something checkable — track this
  velocity, reach this pose, complete this rotation, kick the ball this fast. A
  judge could score them. "Taunting" has no such quantity, so the reward below
  is a GUESS at what reads as smug, and PPO will satisfy the guess to the letter
  while ignoring whatever the guess failed to say. Read the video, not the
  reward curve. Expect some of these to be terrible.

THE STRUCTURAL TRICK
  The shuffle is a time-varying `lin_vel_y` COMMAND, not a bespoke phase clock
  with a matching sway reward. mjlab's existing `track_linear_velocity` then
  pays for the sway for free, and the proven walking recipe supplies the gait.
  Only the STYLE — what the head does — needs new reward terms. Net lateral
  displacement integrates to zero over a cycle, so it shuffles in place with no
  spawn-position reference and no stay-in-place penalty.

VARIANTS
  stare  — the body shuffles, the head DOESN'T MOVE. Locked on you the whole
           time, chin up, head cocked. The "what are you gonna do about it"
           taunt. Reuses the head-hold skill the swivel env proved works, so
           it is the most likely of the three to land.
  groove — the head bobs and rocks WITH the beat instead of holding still.
           More dance, less menace, and it swings 38% of body mass in time with
           the feet, so it is the most likely to simply fall over.
  strut  — same as stare but the sway target is big enough (±5.3 cm) to push
           the CoM outside the ±4.1 cm stance, forcing real weight transfer and
           stepping. Either a swagger or rhythmic faceplanting.

PREDICTED REWARD HACKS (each one has a countermeasure, none is guaranteed)
  - Vibrating in place instead of dancing → the sway target is a COMMANDED
    sinusoid at a set frequency, so faster is not better, only matching is.
  - Falling sideways as far as possible → amplitude is a target to MATCH, via
    the tracking Gaussian, never a quantity to maximise.
  - Standing still and waggling only the head → the style terms are deliberately
    weighted well under the sway reward, so standing still forfeits more than it
    gains. This is the fragile one: check it in wandb.
  - Squat-bouncing or tiptoeing → nothing prevents this. If it happens it will
    be funny and we will see it in the video.
"""

import math
from copy import deepcopy
from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)

# Symmetry must stay OFF: `swagger_pose` cocks the head to ONE side, so a
# mirrored rollout is not an equally-valid version of the same gesture.
ENABLE_SYMMETRY = False

# The sway is the task now that head_pose_tracking is switched off (see below),
# so it takes the weight that term used to carry.
SWAY_WEIGHT = 3.0

# variant -> (peak lateral speed m/s, sway freq Hz, style terms)
# Displacement amplitude = speed / (2*pi*f). Feet sit at +/-4.1 cm.
VARIANTS: dict[str, dict] = {
    "stare": {
        "amplitude": 0.10, "freq": 0.80,          # +/-2.0 cm — inside the stance
        "head_world_still": 1.0,
        "swagger": 0.8,
        "head_bob": 0.0,
    },
    "groove": {
        "amplitude": 0.10, "freq": 0.80,          # +/-2.0 cm
        "head_world_still": 0.0,
        "swagger": 0.0,
        "head_bob": 1.5,
    },
    "strut": {
        "amplitude": 0.20, "freq": 0.60,          # +/-5.3 cm — outside the stance
        "head_world_still": 0.6,
        "swagger": 0.5,
        "head_bob": 0.0,
    },
}

# Chin up (head_pitch negative = up on this robot's sign convention) and head
# cocked. head_roll's mechanical range is only +/-25 deg (0.436 rad), so 0.20
# is a visible tilt with margin to spare.
SWAGGER_PITCH_DELTA = -0.25
SWAGGER_ROLL_DELTA = 0.20


def make_microduck_taunt_env_cfg(
    variant: Literal["stare", "groove", "strut"] = "stare",
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Cocky shuffle env. See VARIANTS for what each flavour changes."""
    assert variant in VARIANTS, f"unknown taunt variant {variant!r}"
    v = VARIANTS[variant]

    cfg = make_microduck_velocity_env_cfg(play=play)

    # ── The dance: swap the twist command for an oscillating one ──────────────
    old = deepcopy(cfg.commands["twist"])
    cfg.commands["twist"] = microduck_mdp.OscillatingVelocityCommandCfg(
        **vars(old), amplitude=v["amplitude"], freq_range=(v["freq"], v["freq"])
    )
    tw = cfg.commands["twist"]
    tw.rel_standing_envs = 0.0        # dedicated dance policy: always dancing
    tw.rel_turn_in_place_envs = 0.0
    tw.rel_heading_envs = 0.0
    # The velocity env ramps rel_standing_envs on a curriculum; it would undo
    # the line above on the first tick.
    cfg.curriculum.pop("standing_envs", None)

    cfg.rewards["track_linear_velocity"].weight = SWAY_WEIGHT

    # ── Free the head so the style terms own it ───────────────────────────────
    # head_pose_tracking would pull the neck toward a (near-zero) command while
    # swagger/bob pull it elsewhere; head_pose_bias would charge the resulting
    # standing offset as "droop". Both must go, along with the bias curriculum.
    # The head_pose COMMAND stays (tiny ranges) so its obs neurons stay alive
    # and the 61D layout is untouched.
    cfg.rewards["head_pose_tracking"].weight = 0.0
    cfg.rewards["head_pose_bias"].weight = 0.0
    cfg.curriculum.pop("head_pose_bias_weight", None)
    cfg.curriculum.pop("head_pose_range", None)

    # ── Style ────────────────────────────────────────────────────────────────
    if v["head_world_still"] > 0.0:
        cfg.rewards["head_world_still"] = RewardTermCfg(
            func=microduck_mdp.head_world_still,
            weight=v["head_world_still"],
            params={"std": 1.5},
        )
    if v["swagger"] > 0.0:
        cfg.rewards["swagger_pose"] = RewardTermCfg(
            func=microduck_mdp.swagger_pose,
            weight=v["swagger"],
            params={
                "pitch_delta": SWAGGER_PITCH_DELTA,
                "roll_delta": SWAGGER_ROLL_DELTA,
                "std": 0.30,
            },
        )
    if v["head_bob"] > 0.0:
        cfg.rewards["head_bob"] = RewardTermCfg(
            func=microduck_mdp.head_bob,
            weight=v["head_bob"],
            params={
                "command_name": "twist",
                "pitch_amp": 0.20,
                "roll_amp": 0.18,
                "pitch_mult": 2.0,   # nod twice per sway cycle
                "roll_mult": 1.0,    # rock once, in time with the feet
                "std": 0.30,
            },
        )

    return cfg


def _rl_cfg(name: str) -> RslRlOnPolicyRunnerCfg:
    c = deepcopy(MicroduckRlCfg)
    c.experiment_name = f"taunt_{name}"
    c.run_name = f"taunt_{name}"
    return c


MicroduckTauntStareRlCfg = _rl_cfg("stare")
MicroduckTauntGrooveRlCfg = _rl_cfg("groove")
MicroduckTauntStrutRlCfg = _rl_cfg("strut")
