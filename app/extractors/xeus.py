"""Frame features from the official ESPnet XEUS checkpoint."""

from pathlib import Path

import torch
from torch import nn


class XEUS(nn.Module):
    def __init__(self, weights):
        super().__init__()
        weights = Path(weights)
        config = weights.with_name("config.yaml")
        for path in (weights, config):
            if not path.is_file():
                raise FileNotFoundError(f"XEUS requires a local file: {path}")

        try:
            from espnet2.tasks.ssl import SSLTask
        except ImportError as exc:
            raise ImportError("xeus requires ESPnet with XEUS support") from exc

        self.model, _ = SSLTask.build_model_from_file(str(config), str(weights), "cpu")
        self.output_dim = self.model.encoder.output_size()

    def forward(self, wave):
        lengths = torch.full(
            (wave.shape[0],), wave.shape[1], dtype=torch.long, device=wave.device
        )
        hidden_states, _, _ = self.model.encode(
            wave, lengths, use_mask=False, use_final_output=False
        )
        return hidden_states[-1].transpose(1, 2)
