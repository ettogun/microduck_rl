# Handoff — Microduck dance/hop work, 2026-08-29

Everything trained so far, how to look at it, what is keeping vs scrap, and the
open threads. Companion to `RUNS.md` (job ids, HF repos, wandb paths).

Context: June is new to RL and has Claude designing and launching runs. There is
NO physical robot until ~December 2026 — everything is sim-only, so "rehearse on
hardware" is never the next step.

---

## 1. How to look at anything

Every policy is a 61D-obs ONNX in `demo/<name>/<name>.onnx`, next to its
`model_*.pt` and a side-view mp4. Play them in the MuJoCo viewer:

```bash
# THE DANCES — each needs the sway it was TRAINED on (see table)
uv run scripts/infer_policy.py --walking demo/<name>/<name>.onnx --new-cmd-obs \
    --taunt-amplitude <A> --taunt-freq <F>

# THE HOPS — steady forward command instead of a sway
uv run scripts/infer_policy.py --walking demo/hop_fwd/hop_fwd.onnx --new-cmd-obs --lin-vel-x 0.25
uv run scripts/infer_policy.py --walking demo/hop_place/hop_place.onnx --new-cmd-obs
```

| policy | file | sway A | freq F |
|---|---|---|---|
| taunt groove  | `demo/taunt_groove/taunt_groove.onnx`   | 0.10 | 0.8 |
| taunt strut   | `demo/taunt_strut/taunt_strut.onnx`     | 0.20 | 0.6 |
| taunt stare   | `demo/taunt_stare/taunt_stare.onnx`     | 0.10 | 0.8 |
| wild step     | `demo/wild_step/wild_step.onnx`         | 0.30 | 0.8 |
| wild nodyaw   | `demo/wild_nodyaw/wild_nodyaw.onnx`     | 0.13 | 0.8 |
| wild nodroll  | `demo/wild_nodroll/wild_nodroll.onnx`   | 0.13 | 0.8 |
| wild chaos    | `demo/wild_chaos/wild_chaos.onnx`       | 0.35 | 0.7 |
| wild shuffle  | `demo/wild_shuffle/wild_shuffle.onnx`   | 0.13 | 0.8 |
| hop (run 1)   | `demo/hop/hop.onnx`                     | — (`--lin-vel-x 0.25`) |
| hop_fwd       | `demo/hop_fwd/hop_fwd.onnx`             | — (`--lin-vel-x 0.25`) |
| hop_place     | `demo/hop_place/hop_place.onnx`          | — |

**Without `--taunt-amplitude` the dances just stand there.** The dance is the
COMMAND, not the weights: the cfg feeds `vy(t) = A*cos(2*pi*F*t)` through the
twist obs slot at 50 Hz. Zero is not merely off-nominal, it is
off-DISTRIBUTION — `rel_standing_envs = 0.0` means these policies never saw an
all-zero twist in 983 M steps.

Keys go to the TERMINAL you launched from, not the viewer window. Ctrl+C quits.

### Re-render a video, or render any older checkpoint

```bash
uv run scripts/render_policy.py <TASK_ID> --checkpoint-file <path.pt> \
    --video-file out_side.mp4 --video-length 500 \
    --distance 0.85 --elevation -10 --azimuth 90      # 180 = rear view
```

`export.py --video` is BROKEN for this path — it wraps a VideoRecorder but never
steps the env, so it writes a zero-frame file. Use `render_policy.py`.

### Pull any iteration from wandb (no manual download)

```bash
uv run scripts/export.py <TASK_ID> --wandb-run-path juneltat-in/mjlab_microduck/<id> \
    --checkpoint 250 --onnx-file out_250.onnx
```

Early checkpoints (0–1000) are where the awkward/funny behaviour lives; every
run saves every 100 or 250 iters. Round 1 taunts converged by ~1250, so
everything after that is polished and boring.

---

## 2. Verdicts

| policy | state | verdict |
|---|---|---|
| taunt stare | SCRAP | undertrained (hung job, 4500 iters); falls at every sway amplitude |
| taunt groove/strut | superseded | the "boring bob" originals; kept for comparison |
| wild step | works, unwanted | genuinely side-steps, air_time 4.29 vs groove 0.005, ZERO falls — user: "no good" |
| **wild nodroll** | **KEEP AS IS** | ~50 deg nod + knees splaying. User approved, no further work wanted. |
| **wild chaos** | **KEEP** | huge head arc, wide stepping, falls 38%. User: "funny... probably too frenetic to work well" |
| wild nodyaw | superseded by shuffle | good motion, but drifts 0.363 m and turns 72 deg per 12 s |
| wild shuffle | FAILED, fix staged | only 0.292 m / 70.0 deg — a 3% heading improvement, and 4x the falls |
| **hop_fwd** | **WORKS** | 48.2% both-feet-airborne, upright 1.00, travels 0.23 m/s |
| **hop_place** | **WORKS** | 52.6% both-feet-airborne, upright 1.00, but drifts 0.518 m and yaws 88.8 deg |
| hop (run 1) | SCRAP | never left the ground; high-stepping walk (hop_progress 0.0038) |

Measured over 12 s, 64 envs, through the REAL mjlab env (see the warning in §4).

---

## 3. The three diagnoses that drove everything

**Why the taunts were boring.** Three causes compounding:
1. Targets too small — `head_bob` asked for 0.20 rad (11.5 deg). Perfectly
   tracking a small target still gives a small motion.
2. Gaussian std WIDER than the amplitude — std 0.30 vs amp 0.20 pays a
   MOTIONLESS head `exp(-(0.2/0.3)^2) = 0.64` of max (swagger_pose: 0.50).
   Nothing to win by moving while action_rate charged for moving, so standing
   still was correctly the argmax.
3. action_rate ramped 10x (-0.1 -> -1.0) by iter 1500 and the runs converged at
   ~1250 — the motion tax peaked exactly as the skill formed.

Plus: at +/-2.0 cm the CoM never left the +/-4.1 cm stance, so a LEAN satisfied
the velocity command and stepping was never required. Sway displacement is
`amplitude / (2*pi*freq)` — to force stepping it must exceed 4.1 cm.

**Why the first hop never jumped.** A two-footed takeoff is not something a
walking gait stumbles into, so the policy never experienced flight and had no
gradient toward it. `reset_airborne` (reverse curriculum) spawns a decaying
fraction of episodes already airborne and rising, 0.6 -> 0 by iter 2400, so the
LANDING is learned first and the takeoff becomes the last mile. It worked:
flight reward was FLAT across the withdrawal (0.082 -> 0.082), proving the
policy generates its own takeoffs rather than riding the handout.

**Why shuffle failed** (fix staged, not yet run). `heading_hold` shipped with
std=0.35 rad against a measured 70 deg drift: `exp(-(1.22/0.35)^2) = 5e-6`. Past
~45 deg the gradient is DEAD and the policy can never steer back; the term
topped out at 0.23 of maximum. This is the taunt's std bug mirrored — too TIGHT
instead of too wide. **A tracking std must span the error the policy ACTUALLY
makes, not the error you wish it made.**

Secondary mechanism worth knowing: the toe swivel is a yaw actuator. Rotating
both planted feet wags the body, which is why nodyaw drifted off-heading in the
first place. Widening the std gives the policy a slope to correct on; if that is
not enough, the swivel itself needs to stop steering (unweight the feet during
the swivel phase, or alternate direction so torques cancel).

---

## 4. Traps — each of these cost real time

- **The bare-MuJoCo measurement harness LIES about these policies.** Building
  `PolicyInference` directly and stepping mujoco reported ALL FIVE wild variants
  as fallen while the training logs showed wild_step at ZERO falls. It skips the
  1 s standby and current limiting that `infer_policy.py:main()` does, and it
  does not set the trunk to z=0.125 / joints to DEFAULT_POSE unless you do it by
  hand. Measure through the real mjlab env (see `scratchpad/measure_env.py`
  pattern) or render with `render_policy.py`.
- **`Episode_Reward/<term>` is the WEIGHTED value.** Comparing raw numbers
  across variants with different weights is meaningless — strut looked like the
  weak taunt until normalising, after which all three were at 0.88–0.98 of max.
- **Smoke-test numbers are not trained numbers.** A 5-iteration smoke test
  reported error_vel_yaw 0.166; the trained policy is 3.22. Do not compare
  across those.
- **World axes are not body axes.** `reset_base` randomises spawn yaw over the
  full circle, so any "forward progress" read off world x is a random projection
  that averages to zero. This silently zeroed hop_progress for a whole run.
- **`status == RUNNING` proves nothing.** HF Jobs cannot detect a stalled
  process. Check that the newest checkpoint TIMESTAMP is advancing. Always pass
  `--timeout` sized to the run (~1 h for 2500 iters at 4096 envs), never the
  12 h default — a hang once billed ~6 h doing nothing.

---

## 5. Open threads

1. **Relaunch shuffle** with the staged std fix (0.35 -> 1.0, weight 2 -> 3).
   ~$2, ~1 h. This is the only way to know whether the std was the whole story
   or whether the swivel's yaw torque needs addressing directly.
2. **Relaunch hop_fwd** with the fixed `airborne_forward_progress`. The current
   policy hops well but its forward motion is incidental (driven by
   track_linear_velocity); the fixed term should make flight actually directed.
3. **hop_place drifts 0.518 m and yaws 88.8 deg.** position_hold is linear so
   its gradient is alive — it is simply outweighed, and the drift may be partly
   physical (hopping perfectly vertically is hard). Raising the weight risks
   suppressing the hop; widening free_radius and accepting slow wander may be
   the better trade.
4. **A true SINGLE hop** was requested but not built. Both hops are REPEATING.
   One discrete jump needs episodic structure (one attempt per episode,
   terminate after landing) — a separate env, closer to the roulade template.

## 6. Launching

```bash
uv run train <TASK_ID> --hf-jobs --flavor l40sx1 --timeout 2h --detach \
  --namespace ettoro --run-name <name> --env.scene.num-envs 4096 \
  --agent.max_iterations 2500 --agent.save_interval 100
```

~$2 and ~1 h per run at 2500 iters. ALWAYS smoke test first:
`uv run train <TASK_ID> --env.scene.num-envs 64 --agent.max_iterations 5`.

Git: all work is committed on `develop` (3 commits, unpushed as of writing).
Demo videos/stills are gitignored — regenerable via `render_policy.py` from the
HF checkpoints listed in `RUNS.md`.
