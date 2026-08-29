"""Render a trained policy to an mp4, headlessly.

`export.py --video` wraps the env in a VideoRecorder but never steps it, so it
writes a zero-frame video. This script does the missing rollout: it builds the
env through the same `load_env_cfg(play=True)` path training used, so the task's
own command manager drives the motion (for the taunt family that is the sway
command — hand-rolling it in infer_policy.py would render a different behavior
than the one that was trained).

    uv run scripts/render_policy.py <TASK_ID> --checkpoint-file <path> \
        --video-file demo/foo/foo.mp4 --video-length 500
"""

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tyro
from rsl_rl.runners import OnPolicyRunner

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder


@dataclass(frozen=True)
class RenderConfig:
    checkpoint_file: str
    video_file: str = "output.mp4"
    video_length: int = 500
    video_height: int | None = 480
    video_width: int | None = 640
    camera: int | str | None = None
    # Camera framing. The stock viewer distance (3.0 m) is set for a human-scale
    # robot; a 25 cm Microduck is a few pixels at that range.
    distance: float | None = 0.85
    elevation: float | None = -10.0
    azimuth: float | None = None
    device: str | None = None
    seed: int | None = None


def run_render(task_id: str, cfg: RenderConfig):
    configure_torch_backends()
    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(task_id, play=True)
    agent_cfg = load_rl_cfg(task_id)

    env_cfg.scene.num_envs = 1
    if cfg.seed is not None:
        env_cfg.seed = cfg.seed
    if cfg.video_height is not None:
        env_cfg.viewer.height = cfg.video_height
    if cfg.video_width is not None:
        env_cfg.viewer.width = cfg.video_width
    if cfg.camera is not None:
        env_cfg.viewer.camera = cfg.camera
    if cfg.distance is not None:
        env_cfg.viewer.distance = cfg.distance
    if cfg.elevation is not None:
        env_cfg.viewer.elevation = cfg.elevation
    if cfg.azimuth is not None:
        env_cfg.viewer.azimuth = cfg.azimuth

    video_path = Path(cfg.video_file).resolve()
    video_path.parent.mkdir(parents=True, exist_ok=True)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
    # Record from step 0 for exactly video_length frames, ignoring episode
    # boundaries — a taunt episode is 1000 steps, longer than we want to watch.
    env = VideoRecorder(
        env,
        video_folder=video_path.parent,
        step_trigger=lambda step: step == 0,
        video_length=cfg.video_length,
        name_prefix=video_path.stem,
        disable_logger=True,
    )
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls(task_id) or OnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(cfg.checkpoint_file, map_location=device)
    policy = runner.get_inference_policy(device=device)

    obs, _ = env.reset()
    with torch.inference_mode():
        for _ in range(cfg.video_length + 1):
            obs, _, _, _ = env.step(policy(obs))

    env.close()

    # VideoRecorder names the file "<prefix>-step-0.mp4"; rename to what was asked.
    produced = sorted(video_path.parent.glob(f"{video_path.stem}*.mp4"))
    produced = [p for p in produced if p != video_path]
    if produced:
        os.replace(produced[0], video_path)
    print(f"Written {video_path}")


def main():
    # Import tasks to populate the registry (matches scripts/export.py).
    import mjlab.tasks  # noqa: F401

    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(list_tasks()),
        add_help=False,
        return_unknown_args=True,
    )
    args = tyro.cli(
        RenderConfig,
        args=remaining_args,
        prog=sys.argv[0] + f" {chosen_task}",
        config=(tyro.conf.AvoidSubcommands, tyro.conf.FlagConversionOff),
    )
    run_render(chosen_task, args)


if __name__ == "__main__":
    main()
