#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

from policy.config import HORIZON, make_policy_config
from sim.panda_bottle_sort import generate_demonstrations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train matched diffusion and flow policies."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-size", type=int, default=60_000)
    return parser.parse_args()


def train_one(
    objective: str,
    states: torch.Tensor,
    actions: torch.Tensor,
    output_root: Path,
    steps: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    config = make_policy_config(objective=objective, device=str(device))
    policy = MultiTaskDiTPolicy(config).to(device).train()
    trainable = [
        parameter for parameter in policy.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable, lr=config.optimizer_lr, weight_decay=config.optimizer_weight_decay
    )
    index_generator = torch.Generator().manual_seed(seed + 101)
    losses: list[dict[str, float | int]] = []
    start = time.perf_counter()

    for step in range(1, steps + 1):
        indices = torch.randint(
            0, states.shape[0], (batch_size,), generator=index_generator
        )
        batch = {
            OBS_STATE: states[indices].to(device, non_blocking=True),
            ACTION: actions[indices].to(device, non_blocking=True),
            # The tiny random CLIP tower contributes a constant conditioning token.
            OBS_LANGUAGE_TOKENS: torch.zeros(
                (batch_size, 1), dtype=torch.long, device=device
            ),
            OBS_LANGUAGE_ATTENTION_MASK: torch.ones(
                (batch_size, 1), dtype=torch.long, device=device
            ),
        }
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, _ = policy(batch)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()

        if step == 1 or step % 100 == 0 or step == steps:
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "grad_norm": float(grad_norm),
                "elapsed_seconds": time.perf_counter() - start,
            }
            losses.append(record)
            print(
                f"[{objective:13s}] step {step:5d}/{steps} "
                f"loss={record['loss']:.5f} grad={record['grad_norm']:.3f}"
            )

    output_dir = output_root / objective
    output_dir.mkdir(parents=True, exist_ok=True)
    policy.eval().save_pretrained(output_dir)
    metadata = {
        "objective": objective,
        "steps": steps,
        "batch_size": batch_size,
        "dataset_size": states.shape[0],
        "seed": seed,
        "horizon": HORIZON,
        "wall_time_seconds": time.perf_counter() - start,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "final_loss": losses[-1]["loss"],
        "loss_history": losses,
    }
    (output_dir / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Training requires a CUDA GPU")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    print(
        f"Generating {args.dataset_size:,} physics-rolled expert windows in memory..."
    )
    states_np, actions_np, expert_metadata = generate_demonstrations(
        args.dataset_size, HORIZON, args.seed + 17
    )
    print(
        f"Expert rollouts: {int(expert_metadata['expert_episodes'])} episodes, "
        f"{100 * expert_metadata['expert_success_rate']:.1f}% success"
    )
    # MultiTaskDiT keeps an explicit observation-time axis even for one state.
    states = torch.from_numpy(np.ascontiguousarray(states_np[:, None, :])).pin_memory()
    actions = torch.from_numpy(np.ascontiguousarray(actions_np)).pin_memory()

    summaries = []
    for objective in ("diffusion", "flow_matching"):
        summaries.append(
            train_one(
                objective,
                states,
                actions,
                args.output,
                args.steps,
                args.batch_size,
                args.seed,
                device,
            )
        )
        torch.cuda.empty_cache()

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "training_summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )
    (args.output / "dataset_summary.json").write_text(
        json.dumps(expert_metadata, indent=2) + "\n"
    )
    print(f"Checkpoints ready in {args.output}")


if __name__ == "__main__":
    main()
