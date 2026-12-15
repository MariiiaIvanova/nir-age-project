"""Frame features from NVIDIA's English NEST-L SSL checkpoint."""

from pathlib import Path

import torch
from torch import nn


class NestLarge(nn.Module):
    def __init__(self, weights):
        super().__init__()
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"NEST-L requires a local .nemo checkpoint: {weights}")

        try:
            from nemo.collections.asr.models import EncDecDenoiseMaskedTokenPredModel
        except ImportError as exc:
            raise ImportError("nest_large requires NeMo with NEST support") from exc

        model = EncDecDenoiseMaskedTokenPredModel.restore_from(
            str(weights), map_location="cpu"
        )
        self.preprocessor = model.preprocessor
        self.encoder = model.encoder
        config = model.cfg.encoder
        self.output_dim = config.feat_out if config.feat_out > 0 else config.d_model

    def forward(self, wave):
        lengths = torch.full((wave.shape[0],), wave.shape[1], dtype=torch.long, device=wave.device)
        features, lengths = self.preprocessor(input_signal=wave, length=lengths)
        frames, lengths = self.encoder(audio_signal=features, length=lengths)
        # Input windows have equal length. Exclude NeMo's trailing padding from StatPool.
        return frames[..., : lengths[0].item()]
