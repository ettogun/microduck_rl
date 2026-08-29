# Spec — Env "Gaze-Locked Pivot" (the swivel)

Date: 2026-08-28.

> **Status**: the STANDING half is built — `Mjlab-Swivel-Flat-MicroDuck`
> (`tasks/microduck_swivel_env_cfg.py`, `tests/test_swivel_cfg.py`). Feet
> planted, head turns to look backwards over its own shoulder, no stepping.
> It is the cheap test of whether the effect reads as uncanny before paying
> for the stepping version specced below. The measured-physics section applies
> to both and is the reason the standing version is a ~40-line delta on the
> velocity recipe rather than a new env.
>
> The STEPPING version below (body pivots 150° underneath a world-fixed head)
> is **design only** — not built.

## The gesture

The robot stands. On trigger, the body pivots in place ~150° by stepping, while
`head_yaw` counter-rotates at exactly the same rate so the **head stays fixed in
the world frame** — gaze locked on the viewer while the body turns around
underneath it. Optional stage 2: the head snaps back to neutral.

This is the Boston-Dynamics/Atlas uncanny-valley move transposed onto a robot
that has no waist. The illusion is carried entirely by `head_yaw`.

## Physical feasibility — MEASURED, not assumed

All numbers below come from probes on `scene_walk.xml` (probe scripts were
throwaway; the settle check reproduces `STAND_Z` = 115 mm at 116.6 mm / 0.1°
tilt, so the standing state is real). Actuators are the MJCF `chosen_actuator`
position servos retuned to a higher gain but keeping the **real XL330 torque
ceiling** (forcerange ±0.96 Nm) — i.e. "is this mechanically possible for a
well-controlled robot", not "does an open-loop kp=0.55 servo hold a stand" (it
does not, by design — training uses BAM).

| Quantity | Measured | Consequence |
|---|---|---|
| `head_yaw` range | ±170° hard, **±153°** at `soft_joint_pos_limit_factor=0.9` | Caps the gesture. Design target **150°**, not 180°. |
| `head_yaw` axis at HOME | `(0, 0, 1)` — exactly vertical | Head yaw is pure pan; no roll/pitch coupling to fight. |
| Waist DOF | **none** — `trunk_base` is rigid to both hips and the neck | The literal Atlas torso-over-hips swivel is impossible. |
| Common-mode `hip_yaw`, feet planted | **±15°** trunk-vs-feet (joints reach ±25–30°), ~3 mm foot slip, 0.1° tilt | Same sign on both legs yaws the trunk. Opposite sign splays the legs and topples. |
| CoM excursion over a full head reversal | **7.4 mm** rearward, ≤3.7 mm lateral | Small vs the ±40.7 mm foot half-spacing. |
| Body yaw reaction to the head slew | **≤0.3°** below the topple threshold | The head's rotational inertia is small even at 38% of body mass. Reaction torque is *not* the problem. |
| Head slew ceiling, no balance controller | 4.5 rad/s | Artifact — see below. |
| Head slew ceiling, 2-gain ankle PD | **~9 rad/s**, peak trunk pitch <1° | Not a mechanical limit. |

**The topple threshold is a controller property, not a robot property.** Sweeping
the probe's servo gain moved it from "falls at every rate" (kp=3) to "survives
6 rad/s" (kp=20); adding a three-line ankle PD moved it to ~9 rad/s. The failure
trace is a slow *backward pitch* drift, not a yaw event — it is the 7.4 mm
rearward CoM shift toppling a robot that has no ankle strategy. A trained policy
compensates this trivially.

**Design consequence: do NOT put a hard head-slew rate cap in the reward.** The
rate the policy can afford is exactly what training discovers. The gesture needs
only ~0.9 rad/s of head counter-rotation anyway (150° over 3 s), a factor of ten
inside the measured ceiling. The gaze-lock itself is easy; **the hard part is
stepping to turn in place while holding the head still.**

### The 150° ceiling is a real constraint

Gaze-lock requires `head_yaw = −(body yaw)`. With `head_yaw` capped at 153° soft,
the maximum gaze-locked pivot is **153°**. There is no way to reach a full 180°.
Note that the 15° of common-mode `hip_yaw` does *not* help here — it buys
trunk-vs-**feet** rotation in a static pose, but a stepping pivot moves the feet,
so the gaze budget is purely `head_yaw` vs trunk. 150° still reads unmistakably
as "the body turned around underneath a fixed head".

## Command encoding — 61D contract preserved

The policy is memoryless (rsl_rl MLP), so it cannot know its own progress through
an episodic maneuver unless progress is in the obs. This is why `ground_pick` /
`spin` / `roller_crouch` all carry a runtime-generated phase clock; same here.

| Slot | Content |
|---|---|
| `twist` [3] | `[cos(2πφ), sin(2πφ), dir]`, period 4 s. `dir ∈ {−1, +1}` selects pivot direction — an otherwise-dead channel put to use (the "dead weights" rule), and semantically honest: it *is* a yaw command. |
| `head_pose` [4] | zero-padded via `zero_command_padding` |
| `body_pose` [6] | zero-padded via `zero_command_padding` |

Extension (not v1): use `head_pose[2]` to command a gaze *offset*, letting the
operator aim the held gaze rather than always latching the t=0 heading.

## Reward design

### The central hazard, and the fix

`gaze_lock` is **maximal when the robot does nothing at all.** A policy that
stands perfectly still holds its head perfectly still in the world frame and
collects the full gaze reward for free. An additive stack would therefore have a
large do-nothing basin — the exact "compromise basin" failure AGENTS.md warns
about, in its worst form.

**Fix: a multiplicative composite.**

```
swivel_reward = pivot_tracking × gaze_lock          # product of Gaussians
```

Do-nothing → `pivot_tracking ≈ 0` → the product collapses to ≈0. Turning the head
instead of the body → `gaze_lock ≈ 0` → also collapses. Neither half is
independently farmable. Per AGENTS.md, pick both stds **wide enough that the
current policy scores visibly**, or the gradient is invisible and nothing moves.

- `pivot_tracking` = `exp(-(base_yaw_world − target(φ))² / std²)`, std ≈ 0.25 rad
  (14°), where `target(φ)` is a **constant-rate ramp** — being ahead of the ramp
  pays *less*, so slow is the argmax and there is no arrival jackpot.
- `gaze_lock` = Gaussian on world-frame head heading vs the heading latched at
  reset. Use the wide+fine blend already implemented in `head_pose_tracking`
  (`std` ~0.30 wide, `fine_std` ~0.10): the wide component keeps gradient alive
  during curriculum widening, the fine one prices the small residual drift that a
  single wide std makes nearly free.
  Compute the heading from the head body's world rotation matrix, forward axis
  projected onto the ground plane — **not** `base_yaw + head_yaw`, which is only
  valid while the trunk is level, and the trunk will not be level mid-step.

### Supporting terms

| Term | Sign convention | Note |
|---|---|---|
| `swivel_reward` (product) | positive weight, ≥0 | the main task term — watch it actually grow |
| `stay_in_place` | self-negating `*_penalty`, **positive** weight | pivot, don't walk an arc. Mirror `spin_stay_in_place`. |
| `foot_slip` | mjlab-base cost ≥0, **negative** weight | pushes toward stepping rather than scuffing the feet round |
| `head_world_still` | self-negating, positive weight, **ramped in late** | penalizes world-frame head *rate*; this is what sells the uncanny look |
| `action_rate`, `joint_torque_rate` | smoothness | curriculum from ~0, introduced AFTER the pivot exists |
| `body_ang_vel` | **exclude the yaw axis** | a yaw-rate penalty directly fights the maneuver; penalize roll/pitch only |

The infallible check applies: every `Episode_Reward/<penalty>` must read ≤ 0 on
every run. A negative weight on a self-negating `*_penalty` double-negates into a
reward for the violation.

`head_world_still` is the term most likely to backfire. AGENTS.md documents a
tight instantaneous head-tracking std taxing walking so hard the policy stood
still. Here the pivot reward pushes back, but the risk is real — keep it at 0
until the pivot is learned, then ramp.

## Curriculum

Steps are `iteration × 24`.

1. **Discovery** — pivot target 60°, wide stds, no smoothness tax, DR at initial
   ranges (CoM 0.003, head-CoM 0.003).
2. **Widen** — pivot target 60° → 150° in discretized stages (`reward_weight` is a
   step function, not an interpolation). Do not advance until the current slice
   consolidates; a metric that steps DOWN at a stage boundary means the pacing is
   wrong — stretch, never advance earlier.
3. **Tighten** — narrow the `gaze_lock` fine std; ramp DR (CoM → 0.015, head-CoM
   → 0.01).
4. **Style** — introduce `action_rate` / `joint_torque_rate` / `head_world_still`.
5. **(stage 2, behind an `ENABLE_SNAP` flag, off for run 1)** — the snap-back.
   Reuse the same slewed-target machinery with the target reversed; do not reward
   "arrived and fast", which is a jackpot.

Symmetry mirror-loss: **OFF**. The gesture is directional, and the 61D symmetry
table would need the `dir` channel to flip sign — same reasoning as `spin`.

Budget estimate: between a simple episodic trick (~1000 iters) and a
curriculum-heavy gait (4000–6000). Call it **2000–3000 at 4096 envs**, because
turn-in-place stepping is already known learnable (the velocity env's
`rel_turn_in_place_envs` bucket trains it).

## Tests to write (CPU, no GPU)

- `head_yaw` soft limit ≥ the configured pivot target — locks the 150° choice
  against a model revision silently invalidating it.
- The gaze reference heading latches per-episode at reset and does **not**
  accumulate across resets.
- Reward weight signs match the intended direction for every term.
- Obs is 61D; `head_pose` / `body_pose` slots are zero-padded.
- The product composite returns ≈0 when either factor's error is large (the
  do-nothing guard, asserted directly).
- `dir` takes both signs and flips the pivot target accordingly.

## Open questions

- Does the pivot come out as clean alternating steps, or as a scuffed shuffle?
  `foot_slip` discourages the latter but the verdict is on the video, not the
  metric. Check which geom touches.
- Single support is where the gaze-lock is hardest and the probes say nothing
  about it — they were all double-support. Expect this to be the frontier.
- Real-robot `head_yaw` travel may be limited by neck cabling well below 153°.
  **Confirm on hardware before committing to 150°** — this is the one number in
  this spec that sim cannot validate.
