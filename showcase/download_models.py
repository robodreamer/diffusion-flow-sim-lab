#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import CLIPTextModel

PROJECT_DIR = Path(__file__).resolve().parents[1]


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        values[key] = value
    return values


def main() -> None:
    models = read_env(PROJECT_DIR / "MODELS.env")
    os.environ.setdefault("HF_HOME", str(PROJECT_DIR / "cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    repo_id = models["TINY_CLIP_MODEL_ID"]
    revision = models["TINY_CLIP_MODEL_REVISION"]
    destination = PROJECT_DIR / "cache" / "models" / "tiny-random-clip"
    revision_file = destination / "SOURCE_REVISION"
    if (
        (destination / "model.safetensors").is_file()
        and revision_file.is_file()
        and revision_file.read_text().strip() == revision
    ):
        print(f"Text-only conditioning tower already ready: {destination}")
        return
    print(f"Fetching tiny random CLIP conditioning tower: {repo_id}@{revision}")
    snapshot_path = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=PROJECT_DIR / "cache" / "huggingface" / "hub",
    )
    text_encoder = CLIPTextModel.from_pretrained(snapshot_path)
    text_encoder.save_pretrained(destination)
    revision_file.write_text(revision + "\n")
    print(f"Text-only conditioning tower ready: {destination}")


if __name__ == "__main__":
    main()
