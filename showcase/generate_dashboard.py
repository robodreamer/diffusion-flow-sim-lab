#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

POLICY_COPY = {
    "diffusion": {
        "title": "Diffusion Policy",
        "eyebrow": "DiT · DDIM action denoising",
        "description": "A state-conditioned transformer denoises a 16-step arm-and-gripper trajectory for bottle sorting.",
        "accent": "#ff8469",
    },
    "flow": {
        "title": "Flow-Matching Policy",
        "eyebrow": "DiT · velocity-field integration",
        "description": "The identical transformer learns a continuous velocity field over the same pick-and-place actions.",
        "accent": "#54d2c8",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def find_video(policy_dir: Path) -> Path | None:
    videos = sorted(policy_dir.rglob("*.mp4"))
    return videos[0] if videos else None


def find_aggregated_metrics(value: object) -> dict:
    if isinstance(value, dict):
        aggregated = value.get("aggregated")
        if isinstance(aggregated, dict) and "pc_success" in aggregated:
            return aggregated
        overall = value.get("overall")
        if isinstance(overall, dict):
            found = find_aggregated_metrics(overall)
            if found:
                return found
        for child in value.values():
            found = find_aggregated_metrics(child)
            if found:
                return found
    return {}


def load_card(run_dir: Path, policy: str) -> dict:
    policy_dir = run_dir / policy
    metadata_path = policy_dir / "metadata.json"
    eval_path = policy_dir / "eval_info.json"
    metadata = (
        json.loads(metadata_path.read_text())
        if metadata_path.exists()
        else {"policy": policy}
    )
    evaluation = json.loads(eval_path.read_text()) if eval_path.exists() else {}
    metrics = find_aggregated_metrics(evaluation)
    video = find_video(policy_dir)
    metadata["metrics"] = metrics
    metadata["video"] = video.relative_to(run_dir).as_posix() if video else None
    return metadata


def fmt_number(value: object, suffix: str = "", digits: int = 1) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value:.{digits}f}{suffix}"


def render_card(card: dict) -> str:
    policy = card["policy"]
    copy = POLICY_COPY[policy]
    video = card.get("video")
    video_html = (
        f'<video controls muted loop playsinline preload="metadata" src="{html.escape(video)}"></video>'
        if video
        else '<div class="missing">No rollout video was produced.</div>'
    )
    metrics = card.get("metrics", {})
    action_steps = card.get("action_steps")
    sampler_label = f"{card.get('sampling_steps', '—')} sampler steps"
    if action_steps:
        sampler_label += f" · replan every {action_steps} actions"

    return f"""
    <article class="policy-card" style="--accent:{copy["accent"]}">
      <div class="card-head">
        <div>
          <p class="eyebrow">{copy["eyebrow"]}</p>
          <h2>{copy["title"]}</h2>
        </div>
        <span class="status">recorded</span>
      </div>
      <p class="description">{copy["description"]}</p>
      <div class="video-shell">{video_html}</div>
      <div class="metrics">
        <div><span>Success</span><strong>{fmt_number(metrics.get("pc_success"), "%")}</strong></div>
        <div><span>Min distance</span><strong>{fmt_number(metrics.get("avg_min_distance"), " m", 3)}</strong></div>
        <div><span>Wall time</span><strong>{fmt_number(card.get("wall_time_seconds"), " s")}</strong></div>
      </div>
      <dl>
        <div><dt>Checkpoint</dt><dd>{html.escape(card.get("model_id", "—"))}</dd></div>
        <div><dt>Revision</dt><dd><code>{html.escape(card.get("model_revision", "—")[:12])}</code></dd></div>
        <div><dt>Execution</dt><dd>{html.escape(sampler_label)}</dd></div>
      </dl>
    </article>
    """


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    cards = [load_card(run_dir, policy) for policy in ("diffusion", "flow")]
    first = cards[0]
    same_setup = all(
        card.get(key) == first.get(key)
        for card in cards[1:]
        for key in ("suite", "task_id", "seed")
    )
    setup_note = (
        f"Matched rollout · {first.get('suite')} / task {first.get('task_id')} / seed {first.get('seed')}"
        if same_setup
        else "Review per-policy metadata; rollout settings differ."
    )
    cards_html = "\n".join(render_card(card) for card in cards)

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Diffusion × Flow — Robot Policy Lab</title>
  <style>
    :root {{ color-scheme: dark; font-family: Inter, ui-sans-serif, system-ui, sans-serif; background:#0a0d12; color:#f1f4f8; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; min-height:100vh; background:radial-gradient(circle at 12% 0%,#1a2633 0,transparent 34%),#0a0d12; }}
    main {{ width:min(1500px,94vw); margin:0 auto; padding:64px 0 80px; }}
    header {{ display:grid; grid-template-columns:1.4fr .6fr; gap:32px; align-items:end; margin-bottom:34px; }}
    .kicker,.eyebrow {{ color:#8ea1b5; text-transform:uppercase; letter-spacing:.16em; font-size:12px; font-weight:750; margin:0 0 10px; }}
    h1 {{ font-size:clamp(40px,6vw,82px); line-height:.92; letter-spacing:-.055em; margin:0; max-width:900px; }}
    h1 span {{ color:#54d2c8; }}
    .intro {{ color:#aeb9c5; font-size:17px; line-height:1.55; max-width:520px; margin:0; }}
    .setup {{ border:1px solid #27313e; background:#10151c; border-radius:999px; padding:11px 16px; display:inline-flex; color:#c6d0da; font-size:13px; margin-bottom:22px; }}
    .grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px; }}
    .policy-card {{ background:linear-gradient(150deg,color-mix(in srgb,var(--accent) 8%,#111720),#0d1117 54%); border:1px solid #26303b; border-top-color:var(--accent); border-radius:20px; padding:22px; box-shadow:0 18px 60px #0008; }}
    .card-head {{ display:flex; justify-content:space-between; gap:20px; align-items:flex-start; }}
    h2 {{ font-size:30px; letter-spacing:-.035em; margin:0; }}
    .status {{ background:color-mix(in srgb,var(--accent) 14%,transparent); color:var(--accent); border:1px solid color-mix(in srgb,var(--accent) 45%,transparent); padding:6px 10px; border-radius:999px; font-size:12px; text-transform:uppercase; letter-spacing:.1em; }}
    .description {{ color:#a9b5c1; min-height:48px; line-height:1.5; }}
    .video-shell {{ background:#05070a; border:1px solid #242c36; border-radius:13px; overflow:hidden; aspect-ratio:1.2; display:grid; place-items:center; }}
    video {{ width:100%; height:100%; object-fit:contain; background:#05070a; }}
    .missing {{ color:#738091; }}
    .metrics {{ display:grid; grid-template-columns:repeat(3,1fr); gap:9px; margin:14px 0; }}
    .metrics div {{ background:#0a0f15; border:1px solid #202a35; border-radius:11px; padding:12px; }}
    .metrics span {{ display:block; color:#7f8d9c; font-size:11px; text-transform:uppercase; letter-spacing:.08em; }}
    .metrics strong {{ display:block; margin-top:5px; font-size:20px; }}
    dl {{ margin:0; display:grid; gap:8px; }}
    dl div {{ display:grid; grid-template-columns:90px 1fr; gap:10px; font-size:13px; }}
    dt {{ color:#778696; }} dd {{ margin:0; overflow-wrap:anywhere; color:#c4ced8; }} code {{ color:var(--accent); }}
    footer {{ color:#687786; font-size:12px; margin-top:24px; }}
    @media (max-width:900px) {{ header,.grid {{ grid-template-columns:1fr; }} .description {{ min-height:auto; }} }}
  </style>
</head>
<body><main>
  <header><div><p class="kicker">Generative robot control</p><h1>Diffusion <span>× Flow</span></h1></div><p class="intro">Two objectives, one transformer, and a fully visible Franka Panda bottle-sorting task—from stock gripper contacts to torque control and rendered rollout.</p></header>
  <div class="setup">{html.escape(setup_note)}</div>
  <section class="grid">{cards_html}</section>
  <footer>LeRobot is pinned to 64b23178d534 · policies are trained locally from the same physics-rolled demonstrations · raw eval artifacts are retained.</footer>
</main></body></html>
"""
    (run_dir / "index.html").write_text(page)
    (run_dir / "summary.json").write_text(
        json.dumps({"policies": cards}, indent=2) + "\n"
    )
    print(f"Dashboard: {run_dir / 'index.html'}")


if __name__ == "__main__":
    main()
