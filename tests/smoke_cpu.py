#!/usr/bin/env python3
"""CPU-only smoke checks that do not require LeRobot, a GPU, or OpenCV."""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.panda_bottle_sort import STATE_DIM, PandaBottleSort, sample_problem


def check_shell_scripts() -> None:
    scripts = sorted((ROOT / "scripts").glob("*.sh"))
    if not scripts:
        raise SystemExit("No scripts/*.sh files found")
    for script in scripts:
        subprocess.run(["bash", "-n", str(script)], check=True)


def check_scene_xml() -> None:
    scene = ROOT / "sim" / "panda_bottle_sort.xml"
    tree = ET.parse(scene)
    root = tree.getroot()
    if root.tag != "mujoco":
        raise SystemExit(f"Unexpected scene root tag: {root.tag}")
    includes = [element.get("file") for element in root.findall("include")]
    expected = "../upstream-menagerie/franka_emika_panda/panda.xml"
    if expected not in includes:
        raise SystemExit("Scene XML is missing the Menagerie Panda include")


def check_dashboard_help() -> None:
    subprocess.run(
        [sys.executable, "-m", "showcase.generate_dashboard", "--help"],
        check=True,
        cwd=ROOT,
    )


def check_cpu_reset() -> None:
    environment = PandaBottleSort(render=False)
    try:
        state = environment.reset(sample_problem(np.random.default_rng(0)))
    finally:
        environment.close()
    if STATE_DIM != 42 or state.shape != (42,):
        raise SystemExit(f"Expected a 42-value state vector, got {state.shape}")
    if not np.isfinite(state).all():
        raise SystemExit("Reset state contains non-finite values")


def main() -> None:
    check_shell_scripts()
    check_scene_xml()
    check_dashboard_help()
    check_cpu_reset()
    print("CPU smoke test passed")


if __name__ == "__main__":
    main()
