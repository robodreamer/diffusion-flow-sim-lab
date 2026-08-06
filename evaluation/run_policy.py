#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import queue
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
from sim.panda_bottle_sort import (
    CONTROL_HZ,
    MAX_EPISODE_STEPS,
    PandaBottleSort,
    sample_problem,
)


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
        f"step {step:03d}  bin distance {distance:.3f} m",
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


def select_policy_action(
    policy: MultiTaskDiTPolicy, state: np.ndarray, device: torch.device
) -> tuple[np.ndarray, float]:
    batch = {
        OBS_STATE: torch.from_numpy(state).unsqueeze(0).to(device),
        OBS_LANGUAGE_TOKENS: torch.zeros((1, 1), dtype=torch.long, device=device),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(
            (1, 1), dtype=torch.long, device=device
        ),
    }
    before = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        action = policy.select_action(batch)
    torch.cuda.synchronize()
    inference_ms = (time.perf_counter() - before) * 1000
    return action.squeeze(0).float().cpu().numpy(), inference_ms


def run_live_session(
    environment: PandaBottleSort,
    policy: MultiTaskDiTPolicy,
    device: torch.device,
    rng: np.random.Generator,
    objective: str,
) -> None:
    """Run a keyboard-controlled session that stays open between tasks."""
    import glfw
    import mujoco.viewer

    key_events: queue.SimpleQueue[int] = queue.SimpleQueue()

    def on_key(keycode: int) -> None:
        key_events.put(keycode)

    problem = sample_problem(rng)
    state = environment.reset(problem)
    policy.reset()
    mode = "ready"
    step = 0
    stable_goal_steps = 0

    viewer = mujoco.viewer.launch_passive(
        environment.model,
        environment.data,
        key_callback=on_key,
        show_left_ui=False,
        show_right_ui=False,
    )

    def reset_task() -> None:
        nonlocal problem, state, mode, step, stable_goal_steps
        problem = sample_problem(rng)
        with viewer.lock():
            state = environment.reset(problem)
        policy.reset()
        mode = "ready"
        step = 0
        stable_goal_steps = 0
        viewer.sync()
        print(
            f"Ready: bottle={problem.bottle_xy.round(3)} bin={problem.bin_xy.round(3)}. "
            "Press SPACE, ENTER, or S to start.",
            flush=True,
        )

    label = "DIFFUSION / DDIM" if objective == "diffusion" else "FLOW MATCHING / EULER"
    print(f"\nInteractive MuJoCo session — {label}", flush=True)
    print("  SPACE / ENTER / S : start or resume policy", flush=True)
    print("  P                 : pause or resume", flush=True)
    print("  R                 : reset to a new task (paused)", flush=True)
    print("  Q / ESC           : close viewer and exit", flush=True)
    print(
        f"Ready: bottle={problem.bottle_xy.round(3)} bin={problem.bin_xy.round(3)}. "
        "Press SPACE, ENTER, or S to start.",
        flush=True,
    )
    viewer.sync()

    exit_requested = False
    try:
        while viewer.is_running() and not exit_requested:
            while True:
                try:
                    keycode = key_events.get_nowait()
                except queue.Empty:
                    break

                if keycode in (glfw.KEY_Q, glfw.KEY_ESCAPE):
                    exit_requested = True
                    break
                if keycode == glfw.KEY_R:
                    reset_task()
                    continue
                if keycode == glfw.KEY_P:
                    if mode == "running":
                        mode = "paused"
                        print("Paused. Press P or SPACE to resume.", flush=True)
                    elif mode == "paused":
                        mode = "running"
                        print("Resumed.", flush=True)
                    continue
                if keycode in (glfw.KEY_SPACE, glfw.KEY_ENTER, glfw.KEY_S):
                    if mode in ("complete", "timeout"):
                        reset_task()
                    mode = "running"
                    print("Policy running...", flush=True)

            if exit_requested:
                break

            if mode != "running":
                viewer.sync()
                time.sleep(0.02)
                continue

            control_start = time.perf_counter()
            action, inference_ms = select_policy_action(policy, state, device)
            previous_phase = environment.phase
            with viewer.lock():
                state, distance, reached = environment.step(action)
            if environment.phase != previous_phase:
                # A queued action chunk belongs to the old physical phase. Ask
                # the policy for a fresh chunk after verified contact/progress.
                policy.reset()
            step += 1
            stable_goal_steps = stable_goal_steps + 1 if reached else 0
            viewer.sync()

            if stable_goal_steps >= 5:
                mode = "complete"
                print(
                    f"Task complete in {step} steps; distance={distance:.3f} m; "
                    f"last inference={inference_ms:.1f} ms. Viewer remains open. "
                    "Press SPACE for a new task, R to reset, or Q to exit.",
                    flush=True,
                )
            elif step >= MAX_EPISODE_STEPS:
                mode = "timeout"
                print(
                    f"Task timed out after {step} steps; distance={distance:.3f} m. "
                    "Viewer remains open. Press SPACE for a new task, R to reset, or Q to exit.",
                    flush=True,
                )

            remaining = 1.0 / CONTROL_HZ - (time.perf_counter() - control_start)
            if remaining > 0:
                time.sleep(remaining)
    finally:
        viewer.close()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Evaluation requires a CUDA GPU")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "videos").mkdir(exist_ok=True)
    device = torch.device("cuda")
    config = make_policy_config(args.objective, str(device), args.sampling_steps)
    policy = MultiTaskDiTPolicy.from_pretrained(
        args.checkpoint, config=config, strict=True
    ).eval()
    rng = np.random.default_rng(args.seed)
    environment = PandaBottleSort(render=not args.live)

    if args.live:
        try:
            run_live_session(environment, policy, device, rng, args.objective)
        finally:
            environment.close()
        return

    episode_results: list[dict] = []
    inference_times: list[float] = []
    evaluation_start = time.perf_counter()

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
                action, inference_ms = select_policy_action(policy, state, device)
                inference_times.append(inference_ms)
                previous_phase = environment.phase
                state, distance, reached = environment.step(action)
                if environment.phase != previous_phase:
                    policy.reset()
                min_distance = min(min_distance, distance)
                stable_goal_steps = stable_goal_steps + 1 if reached else 0
                success = stable_goal_steps >= 5

                frames.append(
                    annotate(environment.render(), args.objective, step, distance)
                )

                if success:
                    break

            result = {
                "episode": episode,
                "success": success,
                "steps": step + 1,
                "min_distance": min_distance,
                "final_distance": environment.distance_to_goal(),
                "bottle_start": problem.bottle_xy.tolist(),
                "bin": problem.bin_xy.tolist(),
                "bottle_final": environment.bottle_position().tolist(),
                "final_phase": environment.phase,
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
        "suite": "direct_mujoco_franka_bottle_sort",
        "task_id": 0,
        "seed": args.seed,
        "sampling_steps": args.sampling_steps,
        "action_steps": config.n_action_steps,
        "task_phases": 8,
        "task_space_safety_shield": True,
        "wall_time_seconds": wall_time,
        "exit_code": 0,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(aggregated, indent=2))


if __name__ == "__main__":
    main()
