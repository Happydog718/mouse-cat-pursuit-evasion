from __future__ import annotations

from pathlib import Path

import torch

from mouse_cat.core.config import GameConfig
from mouse_cat.learning.config import SelfPlayConfig
from mouse_cat.learning.models import ActorCritic


def load_checkpoint_models(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[GameConfig, SelfPlayConfig, ActorCritic, ActorCritic, int]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    game = GameConfig.from_mapping(checkpoint["game_config"])
    training = SelfPlayConfig.from_mapping(checkpoint["self_play_config"])
    mouse_critic_size = int(checkpoint["mouse_model"]["critic.0.weight"].shape[1])
    cat_critic_size = int(checkpoint["cat_model"]["critic.0.weight"].shape[1])
    mouse = ActorCritic(
        int(checkpoint["mouse_model"]["actor.0.weight"].shape[1]),
        mouse_critic_size,
        2,
        training.hidden_size,
        training.initial_log_std,
    ).to(device)
    cat = ActorCritic(
        int(checkpoint["cat_model"]["actor.0.weight"].shape[1]),
        cat_critic_size,
        1,
        training.hidden_size,
        training.initial_log_std,
        binary_action_size=(
            int(checkpoint["cat_model"]["binary_actor.4.weight"].shape[0])
            if "binary_actor.4.weight" in checkpoint["cat_model"]
            else 0
        ),
    ).to(device)
    mouse.load_state_dict(checkpoint["mouse_model"])
    cat.load_state_dict(checkpoint["cat_model"])
    mouse.eval()
    cat.eval()
    return game, training, mouse, cat, int(checkpoint["iteration"])
