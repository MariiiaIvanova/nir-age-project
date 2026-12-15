"""Load the published SpeakerProfiling model and predict age in years."""

import torch
from torch import nn

from .model import Wav2vec2BiEncoder


# Sample statistics for the 462 TRN speakers in the authors' metadata.
# tarun360/SpeakerProfiling: Dataset/data_info_height_age.csv (blob 75f5ef146aea3c26facfe73c913bf34c86316a32)
AGE_MEAN = 30.22082251082252
AGE_STD = 7.725163054874282


class SpeakerProfiling(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        saved = torch.load(checkpoint, map_location="cpu")
        state = {
            key[len("model."):]: value
            for key, value in saved["state_dict"].items()
            if key.startswith("model.")
        }
        self.model = Wav2vec2BiEncoder(num_layers=6, feature_dim=768)
        self.model.load_state_dict(state, strict=True)

    def forward(self, windows):
        batch_size, samples = windows.shape
        _, age, _ = self.model(windows.unsqueeze(1), [samples] * batch_size)
        return age.reshape(batch_size) * AGE_STD + AGE_MEAN
