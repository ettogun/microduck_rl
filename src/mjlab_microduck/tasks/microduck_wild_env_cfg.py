"""Microduck WILD env — the taunt, but actually big.

WHY THIS EXISTS
  The three taunt runs (stare / groove / strut) all converged to a gentle bob.
  Measuring them afterwards found three causes, all pushing the same way, and
  every constant below is a response to one of them:

  1. THE TARGETS WERE TINY. `head_bob` asks for 0.20 rad of nod — 11.5 deg.
     Even PERFECT tracking of that target is a small motion. You cannot get a
     big movement by perfectly tracking a small one.

  2. THE GAUSSIAN std WAS WIDER THAN THE AMPLITUDE. head_bob shipped std=0.30
     against amp=0.20, so a MOTIONLESS head already scored exp(-(0.2/0.3)^2) =
     0.64 of the maximum. swagger_pose was worse at 0.50. There was almost
     nothing left to win by moving, while action_rate charged real cost for
     moving, so standing still was correctly the argmax. Everything here keeps
     std ~= amp/2, which puts the do-nothing score near 0.02.

  3. action_rate RAMPED 10x (-0.1 -> -1.0) BY ITER 1500, and the runs converged
     at ~1250 — the motion tax hit its peak exactly as the skill was forming.
     AGENTS.md already says to introduce smoothness AFTER skill discovery; the
     curriculum here caps at -0.2 and starts late.

  The same audit says the taunt sway was the OTHER half of the problem: at
  +/-2.0 cm the CoM never left the +/-4.1 cm stance, so a lean satisfied the
  velocity command completely and stepping was never required. `step` and
  `chaos` below command a sway wide enough that leaning cannot cover it.

VARIANTS
  step    — body sways and the feet ACTUALLY STEP side to side. Sway is 6 cm,
            outside the stance, so weight transfer is forced rather than
            optional; air_time and swing height are paid properly.
  nodyaw  — emphatic up/down head nods (neck+head stacked, ~50 deg) while the
            toes pivot in and out under it (hip_yaw, +/-25-30 deg of travel).
  nodroll — same nod, but the knees splay apart and back instead (hip_roll,
            +/-22 deg). Narrower joint, so a smaller but wider-looking motion.
  chaos   — everything at once with the regularizers nearly off. This one is
            expected to fall over a lot and is included on purpose: the user
            asked for spectacle over reliability, and the interesting failures
            are the point.

EXPECTED FAILURES (we are accepting these, not preventing them)
  - Marching in place: air_time pays for a foot being airborne, and a foot is
    airborne whether or not the robot goes anywhere. `step` keeps the sway
    command as the thing being tracked, so marching without swaying still
    forfeits the (much larger) tracking reward.
  - Flamingo: standing on one leg maximises air time for that foot. The
    air-time window has an upper bound (0.30 s), so parking a foot in the air
    stops paying.
  - Falling over dramatically: chaos will do this. That is the deal.
"""

import math
from copy import deepcopy
from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
    NUM_STEPS_PER_ENV,
)

# Symmetry stays OFF: nodyaw/nodroll drive a mirrored leg pair and the nod is
# symmetric, but `chaos` inherits swagger's one-sided head cock, and a mirrored
# rollout of that is not the same gesture. Keep the family consistent.
ENABLE_SYMMETRY = False

# The sway is still the task, so it keeps the weight the taunt gave it.
SWAY_WEIGHT = 3.0

# Sway displacement = amplitude / (2*pi*freq). Feet sit at +/-4.1 cm, so
# anything under ~4.1 cm can be satisfied by leaning and will NOT produce steps.
def _amp_for(disp_cm: float, freq: float) -> float:
    """Peak lateral speed (m/s) that yields `disp_cm` of sway at `freq` Hz."""
    return (disp_cm / 100.0) * 2.0 * math.pi * freq


VARIANTS: dict[str, dict] = {
    "step": {
        "disp_cm": 6.0, "freq": 0.8,        # outside the stance -> must step
        "nod": 0.0, "swivel": None,
        "bob_amp": 0.35, "bob_std": 0.18,   # style, but 3x the old amplitude
        "air_time": 6.0, "swing_height": 0.035,
    },
    "nodyaw": {
        "disp_cm": 2.5, "freq": 0.8,        # modest sway; the legs are busy
        "nod": 2.0, "swivel": ("hip_yaw", 0.35, 0.18, 1.5),
        "bob_amp": 0.0, "bob_std": 0.20,
        "air_time": 3.0, "swing_height": 0.02,
    },
    "nodroll": {
        "disp_cm": 2.5, "freq": 0.8,
        "nod": 2.0, "swivel": ("hip_roll", 0.28, 0.15, 1.5),
        "bob_amp": 0.0, "bob_std": 0.20,
        "air_time": 3.0, "swing_height": 0.02,
    },
    "shuffle": {
        # nodyaw's motion, pinned: same nod and toe swivel, but heading-held so
        # it faces forward and position-held so it stays in one spot. nodyaw
        # drifted and slowly turned because an oscillating VELOCITY command only
        # integrates to zero for a perfect tracker.
        "disp_cm": 2.5, "freq": 0.8,
        "nod": 2.0, "swivel": ("hip_yaw", 0.35, 0.18, 1.5),
        "bob_amp": 0.0, "bob_std": 0.20,
        "air_time": 3.0, "swing_height": 0.02,
        "hold": True,
    },
    "chaos": {
        "disp_cm": 8.0, "freq": 0.7,        # wider than anything that stayed up
        "nod": 2.5, "swivel": ("hip_yaw", 0.40, 0.20, 2.0),
        "bob_amp": 0.0, "bob_std": 0.20,
        "air_time": 8.0, "swing_height": 0.045,
    },
}

# Motion-blockers. AGENTS.md: keep these LOW for dynamic tasks — they penalise
# exactly what a big movement physically requires. The velocity recipe runs
# -0.05 / -0.02; these are the dynamic-task settings.
BODY_ANG_VEL_WEIGHT = -0.01
ANGULAR_MOMENTUM_WEIGHT = -0.005
CHAOS_SCALE = 0.2  # chaos runs the regularizers at a fifth of even that


def make_microduck_wild_env_cfg(
    variant: Literal["step", "nodyaw", "nodroll", "chaos", "shuffle"] = "step",
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Big-motion taunt. See VARIANTS for what each flavour changes."""
    assert variant in VARIANTS, f"unknown wild variant {variant!r}"
    v = VARIANTS[variant]
    is_chaos = variant == "chaos"

    cfg = make_microduck_velocity_env_cfg(play=play)

    # ── The dance: an oscillating twist command, same trick as the taunt ──────
    old = deepcopy(cfg.commands["twist"])
    amp = _amp_for(v["disp_cm"], v["freq"])
    cfg.commands["twist"] = microduck_mdp.OscillatingVelocityCommandCfg(
        **vars(old), amplitude=amp, freq_range=(v["freq"], v["freq"])
    )
    tw = cfg.commands["twist"]
    tw.rel_standing_envs = 0.0        # dedicated dance policy: always dancing
    tw.rel_turn_in_place_envs = 0.0
    tw.rel_heading_envs = 0.0
    cfg.curriculum.pop("standing_envs", None)   # would undo the line above

    cfg.rewards["track_linear_velocity"].weight = SWAY_WEIGHT

    # ── Free the head so the style terms own it (same reasoning as taunt) ────
    cfg.rewards["head_pose_tracking"].weight = 0.0
    cfg.rewards["head_pose_bias"].weight = 0.0
    cfg.curriculum.pop("head_pose_bias_weight", None)
    cfg.curriculum.pop("head_pose_range", None)

    # ── Pay for feet leaving the ground ──────────────────────────────────────
    # The taunt inherited air_time at weight 3.0 but earned ~0.005 from it: it
    # never held a foot up for the 125 ms the window needs. Raising the weight
    # only helps once the sway is wide enough to require a step, which is why
    # this moves together with disp_cm.
    cfg.rewards["air_time"].weight = v["air_time"]
    cfg.rewards["foot_swing_height"].params["target_height"] = v["swing_height"]
    cfg.rewards["foot_clearance"].params["target_height"] = v["swing_height"]

    # ── Let it move ──────────────────────────────────────────────────────────
    scale = CHAOS_SCALE if is_chaos else 1.0
    cfg.rewards["body_ang_vel"].weight = BODY_ANG_VEL_WEIGHT * scale
    cfg.rewards["angular_momentum"].weight = ANGULAR_MOMENTUM_WEIGHT * scale

    # action_rate: start low, stay low, and arrive LATE — after the skill
    # exists. The taunt's -1.0 by iter 1500 is what sanded the motion off.
    cap = -0.05 if is_chaos else -0.2
    cfg.rewards["action_rate_l2"].weight = -0.02
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.02},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": cap / 2.0},
                {"step": 2500 * NUM_STEPS_PER_ENV, "weight": cap},
            ],
        },
    )

    # ── Style ────────────────────────────────────────────────────────────────
    if v["nod"] > 0.0:
        cfg.rewards["head_nod"] = RewardTermCfg(
            func=microduck_mdp.head_nod_strong,
            weight=v["nod"],
            params={
                "command_name": "twist",
                "neck_amp": 0.45,
                "head_amp": 0.45,
                "mult": 2.0,          # nod twice per sway cycle
                "std": 0.25,          # ~= amp/2: do-nothing scores ~0.04
            },
        )
    if v["bob_amp"] > 0.0:
        cfg.rewards["head_bob"] = RewardTermCfg(
            func=microduck_mdp.head_bob,
            weight=1.5,
            params={
                "command_name": "twist",
                "pitch_amp": v["bob_amp"],
                "roll_amp": v["bob_amp"] * 0.9,
                "pitch_mult": 2.0,
                "roll_mult": 1.0,
                "std": v["bob_std"],
            },
        )
    if v["swivel"] is not None:
        joint, s_amp, s_std, s_weight = v["swivel"]
        cfg.rewards["leg_swivel"] = RewardTermCfg(
            func=microduck_mdp.leg_swivel,
            weight=s_weight,
            params={
                "command_name": "twist",
                "pattern": rf".*{joint}.*",
                "key": joint,
                "amp": s_amp,
                "mult": 1.0,          # one swivel per sway cycle
                "std": s_std,
            },
        )

    # ── Stay facing forward, in one spot ─────────────────────────────────────
    if v.get("hold", False):
        # Angle-based, not yaw-RATE based: penalising the rate only says "never
        # turn", which leaves the policy unable to steer BACK once it has
        # drifted. Holding the angle lets a drift be corrected.
        # std must span the error the policy ACTUALLY makes, not the error we
        # wish it made. Run 1 shipped std=0.35 against a measured 70 deg drift:
        # exp(-(1.22/0.35)^2) = 0.000005, so once it drifted past ~45 deg the
        # gradient was dead and it could never steer back — heading_hold topped
        # out at 0.23 of maximum. This is the taunt's std bug mirrored (too
        # TIGHT rather than too wide). At std=1.0 a 70 deg error still scores
        # 0.22, so there is a slope to climb all the way home.
        cfg.rewards["heading_hold"] = RewardTermCfg(
            func=microduck_mdp.heading_hold_reward,
            weight=3.0,
            params={"std": 1.0},
        )
        # free_radius must exceed the sway's own displacement or this fights the
        # dance: 2.5 cm of sway inside an 8 cm free radius costs exactly zero.
        cfg.rewards["position_hold"] = RewardTermCfg(
            func=microduck_mdp.position_hold_penalty,
            weight=-4.0,
            params={"free_radius": 0.08},
        )

    return cfg


def _rl_cfg(name: str) -> RslRlOnPolicyRunnerCfg:
    c = deepcopy(MicroduckRlCfg)
    c.experiment_name = f"wild_{name}"
    c.run_name = f"wild_{name}"
    return c


MicroduckWildStepRlCfg = _rl_cfg("step")
MicroduckWildNodYawRlCfg = _rl_cfg("nodyaw")
MicroduckWildNodRollRlCfg = _rl_cfg("nodroll")
MicroduckWildChaosRlCfg = _rl_cfg("chaos")
MicroduckWildShuffleRlCfg = _rl_cfg("shuffle")
