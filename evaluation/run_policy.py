#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

from policy.config import make_policy_config
from sim.panda_push import CONTROL_HZ, MAX_EPISODE_STEPS, PandaPush, sample_problem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute a locally trained policy in MuJoCo."
    )
    parser.add_argument(
        "--objective", choices=("diffusion", "flow_matching"), required=True
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--sampling-steps", type=int, default=20)
    parser.add_argument("--live", action="store_true")
    return parser.parse_args()


def checkpoint_digest(checkpoint: Path) -> str:
    digest = hashlib.sha256()
    with (checkpoint / "model.safetensors").open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def annotate(
    frame: np.ndarray, objective: str, step: int, distance: float
) -> np.ndarray:
    result = frame.copy()
    label = "DIFFUSION / DDIM" if objective == "diffusion" else "FLOW MATCHING / EULER"
    cv2.rectangle(result, (14, 14), (360, 82), (8, 12, 18), -1)
    cv2.putText(
        result, label, (28, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (245, 247, 250), 2
    )
    cv2.putText(
        result,
        f"step {step:03d}  target distance {distance:.3f} m",
        (28, 69),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (175, 192, 208),
        1,
    )
    return result


def write_video(path: Path, frames: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=CONTROL_HZ)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "medium", "crf": "20"}
        for array in frames:
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Evaluation requires a CUDA GPU")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "videos").mkdir(exist_ok=True)
    device = torch.device("cuda")
    config = make_policy_config(args.objective, str(device), args.sampling_steps)
    policy = MultiTaskDiTPolicy.from_pretrained(
        args.checkpoint, config=config, strict=True
    ).eval()
    rng = np.random.default_rng(args.seed)
    environment = PandaPush(render=not args.live)
    episode_results: list[dict] = []
    inference_times: list[float] = []
    evaluation_start = time.perf_counter()

    live_context = None
    if args.live:
        import mujoco.viewer

        live_context = mujoco.viewer.launch_passive(environment.model, environment.data)

    try:
        for episode in range(args.episodes):
            problem = sample_problem(rng)
            state = environment.reset(problem)
            policy.reset()
            frames: list[np.ndarray] = []
            min_distance = environment.distance_to_goal()
            success = False
            stable_goal_steps = 0

            for step in range(MAX_EPISODE_STEPS):
                batch = {
                    OBS_STATE: torch.from_numpy(state).unsqueeze(0).to(device),
                    OBS_LANGUAGE_TOKENS: torch.zeros(
                        (1, 1), dtype=torch.long, device=device
                    ),
                    OBS_LANGUAGE_ATTENTION_MASK: torch.ones(
                        (1, 1), dtype=torch.long, device=device
                    ),
                }
                before = time.perf_counter()
                with (
                    torch.inference_mode(),
                    torch.autocast("cuda", dtype=torch.bfloat16),
                ):
                    action = policy.select_action(batch)
                torch.cuda.synchronize()
                inference_times.append((time.perf_counter() - before) * 1000)
                state, distance, reached = environment.step(
                    action.squeeze(0).float().cpu().numpy()
                )
                min_distance = min(min_distance, distance)
                stable_goal_steps = stable_goal_steps + 1 if reached else 0
                success = stable_goal_steps >= 5

                if not args.live:
                    frames.append(
                        annotate(environment.render(), args.objective, step, distance)
                    )
                else:
                    live_context.sync()
                    time.sleep(1.0 / CONTROL_HZ)

                if success:
                    break

            result = {
                "episode": episode,
                "success": success,
                "steps": step + 1,
                "min_distance": min_distance,
                "final_distance": environment.distance_to_goal(),
                "cube_start": problem.cube_xy.tolist(),
                "goal": problem.goal_xy.tolist(),
                "cube_final": environment.cube_xy().tolist(),
            }
            episode_results.append(result)
            if frames:
                outcome = "success" if success else "failure"
                write_video(
                    args.output / "videos" / f"episode_{episode:03d}_{outcome}.mp4",
                    frames,
                )
            print(
                f"[{args.objective}] episode={episode} success={success} "
                f"min_distance={min_distance:.4f} steps={step + 1}"
            )
    finally:
        if live_context is not None:
            live_context.close()
        environment.close()

    wall_time = time.perf_counter() - evaluation_start
    success_rate = 100.0 * np.mean([result["success"] for result in episode_results])
    aggregated = {
        "pc_success": float(success_rate),
        "avg_min_distance": float(
            np.mean([result["min_distance"] for result in episode_results])
        ),
        "avg_final_distance": float(
            np.mean([result["final_distance"] for result in episode_results])
        ),
        "median_inference_ms": float(np.median(inference_times)),
        "p95_inference_ms": float(np.percentile(inference_times, 95)),
        "eval_s": wall_time,
    }
    eval_info = {"aggregated": aggregated, "episodes": episode_results}
    (args.output / "eval_info.json").write_text(json.dumps(eval_info, indent=2) + "\n")
    metadata = {
        "policy": "diffusion" if args.objective == "diffusion" else "flow",
        "objective": args.objective,
        "model_id": f"local/multi_task_dit_{args.objective}",
        "model_revision": checkpoint_digest(args.checkpoint),
        "suite": "direct_mujoco_franka_panda_push",
        "task_id": 0,
        "seed": args.seed,
        "sampling_steps": args.sampling_steps,
        "action_steps": config.n_action_steps,
        "wall_time_seconds": wall_time,
        "exit_code": 0,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(aggregated, indent=2))


if __name__ == "__main__":
    main()
