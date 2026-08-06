from __future__ import annotations

from pathlib import Path

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.multi_task_dit.configuration_multi_task_dit import (
    MultiTaskDiTConfig,
)

from sim.panda_bottle_sort import ACTION_DIM, STATE_DIM

HORIZON = 16
N_ACTION_STEPS = 8


def make_policy_config(
    objective: str,
    device: str,
    sampling_steps: int = 20,
    project_dir: Path | None = None,
) -> MultiTaskDiTConfig:
    if project_dir is None:
        project_dir = Path(__file__).resolve().parents[1]
    clip_path = str(project_dir / "cache" / "models" / "tiny-random-clip")

    return MultiTaskDiTConfig(
        objective=objective,
        n_obs_steps=1,
        horizon=HORIZON,
        n_action_steps=N_ACTION_STEPS,
        input_features={
            "observation.state": PolicyFeature(
                type=FeatureType.STATE, shape=(STATE_DIM,)
            ),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,)),
        },
        device=device,
        use_amp=False,
        hidden_dim=256,
        num_layers=5,
        num_heads=8,
        dropout=0.0,
        timestep_embed_dim=256,
        use_positional_encoding=False,
        use_rope=True,
        vision_encoder_name=clip_path,
        text_encoder_name=clip_path,
        image_crop_shape=None,
        optimizer_lr=3e-4,
        optimizer_weight_decay=1e-6,
        noise_scheduler_type="DDIM",
        num_train_timesteps=50,
        num_inference_steps=sampling_steps,
        num_integration_steps=sampling_steps,
        integration_method="euler",
        timestep_sampling_strategy="uniform",
    )
