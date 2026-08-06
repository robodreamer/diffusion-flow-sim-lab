#!/usr/bin/env python3
from __future__ import annotations

import subprocess

import gymnasium
import mujoco
import numpy as np
import torch


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see a CUDA GPU")

    import lerobot  # noqa: F401
    from lerobot.policies.multi_task_dit.modeling_multi_task_dit import (
        MultiTaskDiTPolicy,  # noqa: F401
    )

    from sim.panda_bottle_sort import BottleSortProblem, PandaBottleSort

    environment = PandaBottleSort(render=True)
    state = environment.reset(
        BottleSortProblem(
            bottle_xy=np.array([0.56, -0.10]), bin_xy=np.array([0.60, 0.12])
        )
    )
    frame = environment.render()

    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"CUDA: {torch.version.cuda}; GPU: {gpu}")
    print(
        f"PyTorch: {torch.__version__}; MuJoCo: {mujoco.__version__}; Gymnasium: {gymnasium.__version__}"
    )
    print(
        f"Transparent Panda bottle-sort model: {environment.model.nq} qpos, "
        f"{environment.model.nu} actuators, {environment.model.nbody} bodies"
    )
    print(f"State: {state.shape}; offscreen render: {frame.shape}")
    environment.close()
    print("LeRobot MultiTask DiT import and direct Menagerie/MuJoCo execution: OK")


if __name__ == "__main__":
    main()
