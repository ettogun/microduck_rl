"""Microduck HOP env — small forward jumps.

WHAT THIS IS, PRECISELY
  A jump, for this robot, means BOTH FEET OFF THE GROUND AT ONCE. That is the
  whole distinction from the walking recipe, which always keeps one foot down
  no matter how fast you drive it. So the maneuver is encoded as a hard state
  gate (`_both_feet_airborne`) rather than as a bonus on top of a gait —
  AGENTS.md: encode what counts as the maneuver in gates, not in nudges.

  This trains a REPEATED forward hop rather than one standing long jump. That
  is the deliberate choice: a repeating hop can be built on the velocity recipe
  (keeping its DR, obs, noise, delays and NaN guards for free), it gives PPO a
  dense stream of takeoffs to learn from instead of one attempt per episode,
  and a duck bunny-hopping across the floor reads as a jump on video just as
  well as a single leap does. A one-shot standing long jump is a different,
  harder env and would want the roulade template.

THE REWARD, AND WHY EACH PIECE IS THERE
  - `hop_progress` — forward distance covered while both feet are airborne.
    Potential-based (pays the per-step delta), so nothing can be farmed by
    holding a pose, and per-step capped so no single ballistic hurl banks a
    jackpot.
  - `hop_flight` — a small, capped reward for airborne time. This exists only
    to make the FIRST takeoff discoverable; without it, flight distance is a
    reward the policy can never stumble into, because it never leaves the
    ground by accident. It is weighted well under hop_progress so hanging in
    the air without travelling is not the argmax.
  - `air_time` / `foot_swing_height` inherited from velocity, raised, to shape
    the legs into a push rather than a shuffle.
  - Impact: the velocity stack's own upright + termination handle the landing.
    Feet are what should hit the ground, so foot contact is NOT penalised;
    trunk contact already terminates.

WHY v2 ADDS A REVERSE CURRICULUM (the first run failed)
  Run 1 (`hop`, 2500 iters) collected hop_progress = 0.0038 — essentially zero.
  It learned a high-stepping forward WALK: air_time 5.19, but one foot always
  down. The cause is not the weights. A two-footed takeoff is not something a
  walking gait stumbles into, so the policy never once experienced being
  airborne and there was no gradient pointing at it; PPO settled on the nearest
  behaviour that pays. `reset_airborne` starts a decaying fraction of episodes
  ALREADY IN THE AIR AND RISING, so the landing is learned first and the
  takeoff becomes the last mile instead of an unreachable prerequisite.
  AGENTS.md records reverse-curriculum spawns as the fix for exactly this.

  These are FRESH runs, not resumes. Run 1's policy has converged on "never
  leave the ground"; handing it airborne spawns would mostly generate data far
  off its own distribution while it sat in that local optimum.

PREDICTED HACKS
  - Diving forward: airborne and moving forward, but face-first. Countered by
    the cos(tilt) > 0.7 gate inside hop_progress — a dive pays zero.
  - Hopping in place: airborne, no forward motion. hop_progress pays the
    forward delta, which is ~0 in place, and CHARGES backward motion.
  - Flamingo / maximum hang time: hop_flight is capped at 0.35 s, so hanging
    stops paying while hop_progress keeps rewarding distance.
  - Tiptoe skimming (never really airborne, just light contact): the gate reads
    the contact sensor, not foot height, so skimming still counts as grounded.
"""

import math
from copy import deepcopy

from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
    NUM_STEPS_PER_ENV,
)

ENABLE_SYMMETRY = False

# A hop is a forward maneuver, so the twist command is a steady forward push
# rather than the taunt's sinusoid. Kept modest: this is a SMALL jump, and
# commanding a high speed just retrains the walking gait.
HOP_VX_RANGE = (0.15, 0.35)
# In-place hop: vx stays tiny but NON-ZERO so the twist slot keeps live inputs
# (AGENTS.md: a command input that is never non-zero has dead weights forever).
PLACE_VX_RANGE = (-0.02, 0.02)

FLIGHT_WEIGHT = 1.0        # discovery aid only — see module docstring
PLACE_FLIGHT_WEIGHT = 6.0  # in place there is no distance term, so flight IS the task
PROGRESS_WEIGHT = 40.0     # distance is metres/step, so the weight is large
MAX_FLIGHT_S = 0.35
POSITION_FREE_RADIUS = 0.10

# Reverse curriculum: fraction of episodes spawned already airborne, decaying so
# the robot has to earn the flight it was being handed. Ends well before the run
# does, leaving ~1000 iters of purely self-generated takeoffs.
AIRBORNE_STAGES = [
    {"step": 0, "fraction": 0.6},
    {"step": 600 * NUM_STEPS_PER_ENV, "fraction": 0.4},
    {"step": 1200 * NUM_STEPS_PER_ENV, "fraction": 0.2},
    {"step": 1800 * NUM_STEPS_PER_ENV, "fraction": 0.05},
    {"step": 2400 * NUM_STEPS_PER_ENV, "fraction": 0.0},
]


def make_microduck_hop_env_cfg(
    variant: Literal["fwd", "place"] = "fwd",
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Small hops. `fwd` travels forward; `place` hops on the spot."""
    assert variant in ("fwd", "place"), f"unknown hop variant {variant!r}"
    is_place = variant == "place"
    cfg = make_microduck_velocity_env_cfg(play=play)

    # ── Command: steady forward push, never zero ─────────────────────────────
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = PLACE_VX_RANGE if is_place else HOP_VX_RANGE
    tw.ranges.lin_vel_y = (-0.02, 0.02)     # tiny, non-zero: keeps the slot alive
    tw.ranges.ang_vel_z = (-0.02, 0.02)     # (AGENTS.md: no dead command inputs)
    tw.rel_standing_envs = 0.0              # dedicated hop policy: always hopping
    tw.rel_turn_in_place_envs = 0.0
    tw.rel_heading_envs = 0.0
    cfg.curriculum.pop("standing_envs", None)

    # ── Free the head: nothing here needs a head pose objective ──────────────
    cfg.rewards["head_pose_tracking"].weight = 0.0
    cfg.rewards["head_pose_bias"].weight = 0.0
    cfg.curriculum.pop("head_pose_bias_weight", None)
    cfg.curriculum.pop("head_pose_range", None)

    # ── The jump ─────────────────────────────────────────────────────────────
    if not is_place:
        cfg.rewards["hop_progress"] = RewardTermCfg(
            func=microduck_mdp.airborne_forward_progress,
            weight=PROGRESS_WEIGHT,
            params={
                "sensor_name": "feet_ground_contact",
                "upright_min": 0.7,
                "max_step_gain": 0.02,
            },
        )
    cfg.rewards["hop_flight"] = RewardTermCfg(
        func=microduck_mdp.both_feet_flight_time,
        weight=PLACE_FLIGHT_WEIGHT if is_place else FLIGHT_WEIGHT,
        params={"sensor_name": "feet_ground_contact", "max_flight_s": MAX_FLIGHT_S},
    )

    # In place, nothing else stops it drifting: flight time pays the same
    # wherever the robot ends up, so without this it will happily bunny-hop
    # across the floor and still collect full reward.
    if is_place:
        cfg.rewards["position_hold"] = RewardTermCfg(
            func=microduck_mdp.position_hold_penalty,
            weight=-6.0,
            params={"free_radius": POSITION_FREE_RADIUS},
        )

    # ── Reverse curriculum: hand it the airborne state it cannot discover ────
    cfg.events["reset_airborne"] = EventTermCfg(
        func=microduck_mdp.reset_airborne,
        mode="reset",
        params={
            "height_range": (0.03, 0.07),
            "vz_range": (0.4, 1.0),
            "vx_range": (0.0, 0.0) if is_place else (0.20, 0.50),
            "fraction_stages": AIRBORNE_STAGES,
        },
    )

    # Push off properly rather than shuffling.
    cfg.rewards["air_time"].weight = 6.0
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.04
    cfg.rewards["foot_clearance"].params["target_height"] = 0.04

    # ── Let it move ──────────────────────────────────────────────────────────
    # A hop is ballistic: the trunk MUST pitch and the body MUST carry angular
    # momentum through takeoff and landing. These regularizers price exactly
    # that, so they stay low (AGENTS.md: motion-blockers low for dynamic tasks).
    cfg.rewards["body_ang_vel"].weight = -0.01
    cfg.rewards["angular_momentum"].weight = -0.005

    # action_rate arrives late and stays mild: a takeoff is a big fast joint
    # movement, and an attempt-tax during skill discovery makes standing win.
    cfg.rewards["action_rate_l2"].weight = -0.02
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.02},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -0.1},
                {"step": 2500 * NUM_STEPS_PER_ENV, "weight": -0.2},
            ],
        },
    )

    return cfg


def _hop_rl_cfg(name: str) -> RslRlOnPolicyRunnerCfg:
    c = deepcopy(MicroduckRlCfg)
    c.experiment_name = f"hop_{name}"
    c.run_name = f"hop_{name}"
    return c


MicroduckHopFwdRlCfg = _hop_rl_cfg("fwd")
MicroduckHopPlaceRlCfg = _hop_rl_cfg("place")
# Back-compat for the first (failed) run's task registration.
MicroduckHopRlCfg = MicroduckHopFwdRlCfg
