# Training runs — 2026-08-29

Job IDs live only in a chat session; these are here so the runs can be found
again from a cold start. Everything below is on Hugging Face and survives the
local machine being off.

## Swivel (DONE) — standing head reversal

- Task: `Mjlab-Swivel-Flat-MicroDuck`
- 6000 iters @ 4096 envs, `l40sx1`, ~2.5 h, ~$4.40
- Checkpoints: https://huggingface.co/ettoro/swivel-full
- Result: 1.2 deg tracking error at 149 deg, 0 falls in 64x400 steps,
  works both directions (left 2.2 deg / right 3.3 deg error).
- Artifacts in `demo/swivel/`: videos, stills, ONNX, final checkpoint.

## Taunt (DONE) — cocky shuffle, 3 variants in parallel

10000 iters @ 4096 envs each, `l40sx1`. groove and strut finished clean in ~4 h.
stare HUNG at iteration 4624 (see below) and was killed at ~9 h.

| variant | task id | job id | wandb | checkpoints |
|---|---|---|---|---|
| stare  | `Mjlab-Taunt-Stare-MicroDuck`  | `6a92a3f545686a1580c14773` | `juneltat-in/mjlab_microduck/w3kvrsaf` | https://huggingface.co/ettoro/taunt-stare |
| groove | `Mjlab-Taunt-Groove-MicroDuck` | `6a92a3fa984507d9db4eb4b7` | `juneltat-in/mjlab_microduck/9k08chm4` | https://huggingface.co/ettoro/taunt-groove |
| strut  | `Mjlab-Taunt-Strut-MicroDuck`  | `6a92a3fe984507d9db4eb4b9` | `juneltat-in/mjlab_microduck/sd196nv6` | https://huggingface.co/ettoro/taunt-strut |

Artifacts in `demo/taunt_*/`: side + rear videos, ONNX, final checkpoint.
Final checkpoints are `model_9999.pt` for groove/strut, `model_4500.pt` for stare.

### All three converged by ~iteration 1250 — 10000 was ~8x too many

The signature style terms are flat for the last 87% of each run:

| run | term | iter 1250 | iter 8750 |
|---|---|---|---|
| groove | `head_bob` | 1.42 | 1.45 |
| strut | `swagger_pose` | 0.47 | 0.48 |
| strut | `head_world_still` | 0.48 | 0.53 |

Mean reward drifts 166->174 (groove) and 151->156 (strut) over those 7500
iterations, but that is regularizer drift, not skill. Budget ~1500 iters for
this task family next time; ~$6.40 of each $7.30 run bought nothing measurable.

`Episode_Reward` logs the WEIGHTED value and the variants use different weights
(see `VARIANTS` in the cfg). Normalized, all three saturate their signature term
at ~0.88-0.98 of max — strut is NOT the weak one despite its lower raw numbers.
Its real cost is the +/-5.3 cm sway stepping outside the stance:
`error_vel_xy` 0.31 vs groove's 0.17, and a residual `fell_over` of 0.08.

### The stare hang — status RUNNING is not proof of progress

The job reported RUNNING for ~6 h while doing nothing. Log froze mid-stride at
iteration 4624 / `Time elapsed: 01:55:30`, no traceback; re-fetching returned a
byte-identical tail. A crash gives a traceback and flips to ERROR; silence with
no exit is a hang — most likely a Hub upload that never returned and never timed
out (it died right on a 250-iteration checkpoint boundary). Billing does not
care what a process is waiting on.

Check PROGRESS, not status: the newest checkpoint timestamp should advance every
250 iters (~6 min at 1.5 s/iter). If it is 30 min stale, the job is wedged.
Killing it is safe — checkpoints already on the Hub survive.

### Rendering a trained policy

`export.py --video` is BROKEN for this path: it wraps the env in a VideoRecorder
but never steps it, so it writes a zero-frame file. Use `scripts/render_policy.py`
(added 2026-08-29), which does the missing rollout and builds the env through the
same `load_env_cfg(play=True)` path training used — so the task's own command
manager drives the motion:

```bash
uv run scripts/export.py <TASK_ID> --checkpoint-file <path> --onnx-file out.onnx
uv run scripts/render_policy.py <TASK_ID> --checkpoint-file <path> \
    --video-file demo/foo/foo_side.mp4 --video-length 500 \
    --distance 0.85 --elevation -10 --azimuth 90     # 180 = rear view
```

The stock viewer distance (3.0 m) is framed for a human-scale robot; a 25 cm
Microduck is a few pixels at that range. Reward curves cannot answer whether the
taunt looks cocky — watch the video.

### The taunt dance lives in the COMMAND, not the weights

`infer_policy.py` will NOT dance these policies. The cfg swaps the twist command
for `OscillatingVelocityCommand` — `vy(t) = amplitude*cos(2*pi*f*t + phi0)`, fed
to the policy through the twist obs slot at 50 Hz. `infer_policy.py` only writes
a STATIC twist from `--lin-vel-y` / arrow keys, so there is no oscillation to
track and the duck just stands there.

Zero is worse than off-nominal, it is off-DISTRIBUTION: the cfg sets
`rel_standing_envs = 0.0` ("always dancing"), so these policies never saw an
all-zero twist in 983 M steps. Same footgun as the posture flag in the vx slot.

To rehearse on hardware, the runtime must generate the sinusoid itself, with the
variant's trained values: groove and stare 0.10 m/s @ 0.8 Hz, strut 0.20 m/s @
0.6 Hz. `infer_policy.py` has no flag for this yet.

## Wild + Hop round 1 (DONE 2026-08-29 ~14:00 UTC) — the big-motion retry

2500 iters @ 4096 envs each, `l40sx1`, ~1 h, ~$2 each (~$11 for all five).
`--timeout 2h` (NOT the 12 h default), checkpoints every 100 iters (25 per run,
so the early awkward phase is densely captured this time).

| variant | task id | job id | checkpoints |
|---|---|---|---|
| step     | `Mjlab-Wild-Step-MicroDuck`    | `6a9333d3984507d9db4ebe71` | https://huggingface.co/ettoro/wild-step |
| nodyaw   | `Mjlab-Wild-Nodyaw-MicroDuck`  | `6a9333d7984507d9db4ebe73` | https://huggingface.co/ettoro/wild-nodyaw |
| nodroll  | `Mjlab-Wild-Nodroll-MicroDuck` | `6a9333dc984507d9db4ebe75` | https://huggingface.co/ettoro/wild-nodroll |
| chaos    | `Mjlab-Wild-Chaos-MicroDuck`   | `6a9333e1984507d9db4ebe77` | https://huggingface.co/ettoro/wild-chaos |
| hop      | `Mjlab-Hop-Flat-MicroDuck`     | `6a9333e6984507d9db4ebe79` | https://huggingface.co/ettoro/hop |

wandb project `mjlab_microduck`, experiment names `wild_step` / `wild_nodyaw` /
`wild_nodroll` / `wild_chaos` / `hop`.

Expected finish ~1 h after launch. If a checkpoint timestamp has not advanced in
~15 min (checkpoints land every 100 iters ~= 2.5 min), the job is wedged — the
2 h timeout will reclaim it, but kill it rather than wait.

### Round 1 results — judged on video, user verdicts

| variant | outcome | verdict |
|---|---|---|
| chaos   | huge head arc, wide stepping, falls 38% | FUNNY, kept as-is. "probably too frenetic to work well" |
| step    | genuinely side-steps, air_time 4.29 vs groove's 0.005 (~850x), ZERO falls | technically the cleanest, but user: "no good" |
| nodroll | ~50 deg nod + knees splaying, mostly upright | GOOD AS IS — do not touch, no further work wanted |
| nodyaw  | ~50 deg nod + toes pivoting, mostly upright | good movement, but DRIFTS and turns -> `shuffle` fixes this |
| hop     | high-stepping forward WALK, hop_progress 0.0038 | FAILED to jump; superseded by hop-fwd/hop-place |

The fix worked on the dances: air_time went from 0.005 (groove) to 4.29 (step)
and 6.13 (chaos). Artifacts in `demo/wild_*/` and `demo/hop/` (side videos,
ONNX, final checkpoint `model_2499.pt`).

Playback needs each variant's own trained sway (the dance is the COMMAND):

```bash
# chaos 0.35 @ 0.7 | step 0.30 @ 0.8 | nodyaw/nodroll 0.13 @ 0.8
uv run scripts/infer_policy.py --walking demo/wild_chaos/wild_chaos.onnx \
    --new-cmd-obs --taunt-amplitude 0.35 --taunt-freq 0.7
uv run scripts/infer_policy.py --walking demo/hop/hop.onnx --new-cmd-obs --lin-vel-x 0.25
```

WARNING — the bare-MuJoCo measurement harness (constructing PolicyInference
directly and stepping mujoco) is NOT trustworthy for these policies: it reported
all five as fallen while the training logs showed wild_step at ZERO falls over
full 1000-step episodes. It skips the 1 s standby and current limiting that
`infer_policy.py:main` does. Render through `scripts/render_policy.py` (the real
mjlab env) to judge behaviour.

### Why these exist: the measured cause of the boring taunt

Three things compounded, and every constant in the new cfgs answers one:

1. TARGETS TOO SMALL. `head_bob` asks for 0.20 rad (11.5 deg) of nod. Perfectly
   tracking a small target still gives a small motion.
2. GAUSSIAN std WIDER THAN THE AMPLITUDE. head_bob had std 0.30 vs amp 0.20, so
   a MOTIONLESS head scored exp(-(0.2/0.3)^2) = 0.64 of max; swagger_pose paid
   0.50 for doing nothing. Nothing left to win by moving, while action_rate
   charged real cost for moving. Standing still was correctly the argmax.
   New terms keep std ~= amp/2, putting the do-nothing score near 0.02.
3. action_rate RAMPED 10x (-0.1 -> -1.0) BY ITER 1500 and the runs converged at
   ~1250 — the motion tax peaked as the skill formed. New curriculum caps at
   -0.2 and starts at iter 1500.

Plus the sway itself: at +/-2.0 cm the CoM never left the +/-4.1 cm stance, so a
LEAN satisfied the velocity command completely and stepping was never required.
`step` (6 cm) and `chaos` (8 cm) command a sway leaning cannot cover.

Measured on the taunt finals (15 s rollouts, steady-state peak-to-peak):
groove moved its biggest leg joint 2.1 deg and its head 23.7 deg; strut 13.1 deg
leg / 3.6 deg head. stare fell over in a bare-MuJoCo harness at EVERY sway
amplitude including its trained one — it is the 4500-iter hung checkpoint and
was scrapped.

### Playback: the taunt policies need their sway fed to them

`infer_policy.py` gained `--taunt-amplitude` / `--taunt-freq` (2026-08-29). The
dance is the twist COMMAND, not the weights, so without these flags the duck
just stands there:

```bash
uv run scripts/infer_policy.py --walking demo/taunt_groove/taunt_groove.onnx \
    --new-cmd-obs --taunt-amplitude 0.10 --taunt-freq 0.8   # strut: 0.20 @ 0.6
```

Any iteration can be pulled straight from wandb without a manual download:

```bash
uv run scripts/export.py <TASK_ID> --wandb-run-path <entity/project/run_id> \
    --checkpoint 250 --onnx-file out_250.onnx
```

## Round 2 (RUNNING, launched 2026-08-29 ~15:0x UTC) — the shuffle + hop fixes

2500 iters @ 4096 envs, `l40sx1`, `--timeout 2h`, checkpoints every 100.

| variant | task id | job id | checkpoints |
|---|---|---|---|
| shuffle   | `Mjlab-Wild-Shuffle-MicroDuck` | `6a934fa1984507d9db4ec0ce` | https://huggingface.co/ettoro/wild-shuffle |
| hop-fwd   | `Mjlab-Hop-Fwd-MicroDuck`      | `6a934fa6984507d9db4ec0d0` | https://huggingface.co/ettoro/hop-fwd |
| hop-place | `Mjlab-Hop-Place-MicroDuck`    | `6a934fac45686a1580c161b6` | https://huggingface.co/ettoro/hop-place |

wandb experiment names `wild_shuffle` / `hop_fwd` / `hop_place`.

### shuffle = nodyaw, pinned

nodyaw's movement was approved; it just drifted and slowly turned. An
oscillating VELOCITY command only integrates back to zero for a PERFECT
tracker, and real tracking error accumulates. Two terms fix it, and nothing
else changed (a test asserts shuffle's style params stay identical to nodyaw's):

- `heading_hold_reward` (weight 2.0, std 0.35) — holds the SPAWN heading by
  ANGLE. Penalising yaw-RATE instead would only say "never turn", leaving the
  policy unable to steer BACK once drifted.
- `position_hold_penalty` (weight -4.0, free_radius 0.08) — costs drift beyond
  8 cm. The sway is only 2.5 cm, so inside the radius the term is EXACTLY zero
  and the dance is untouched; only genuine drift is charged.

### Both hops: fresh runs with a reverse curriculum

Round 1's hop failed because a two-footed takeoff is not something a walking
gait stumbles into — the policy never experienced flight, so there was no
gradient toward it, and PPO settled for a high-stepping march.

`reset_airborne` spawns a decaying fraction of episodes ALREADY AIRBORNE AND
RISING (0.6 -> 0.4 -> 0.2 -> 0.05 -> 0.0 by iter 2400), so the LANDING is
learned first and the takeoff becomes the last mile. VERIFIED at 128 envs:
59% spawn rising, vz up to 0.99 m/s, trunk lifted to 0.198 m vs 0.125 nominal;
`place` spawns with EXACTLY zero horizontal velocity, `fwd` with up to 0.49 m/s.

These are FRESH, not resumes: round 1's policy converged on "never leave the
ground", so airborne data would arrive far off its own distribution.

`hop-place` drops the distance term entirely (flight time IS the task there) and
adds position_hold — otherwise flight pays the same wherever it lands and it
bunny-hops across the floor at full reward.

NOTE: "hop in place" is a REPEATING hop, not one discrete jump. A single
deliberate jump needs episodic structure (one attempt per episode, terminate
after landing) and would be a separate env.

## GPU bake-off (measured, 4096 envs, this robot)

| flavor | s/iter | $/h | notes |
|---|---|---|---|
| `rtx-pro-6000` | 1.29 | 2.75 | fastest, but only 1.14x over l40s for 1.53x the price |
| `l40sx1` | 1.47 | 1.80 | best value; what we use |
| `a100-large` | 1.90 | 2.50 | slower AND pricier — its tensor cores are wasted here |
| `l4x1` | 2.55 | 0.80 | cheapest per unit of work, but slowest and hard to schedule |

Only a 2x spread across four GPU generations: this workload is not GPU-bound.
`a10g-large` never scheduled in over an hour; the cheap flavors are contended.
