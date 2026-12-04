"""Run Vox-Profile age inference on fixed-length speech windows."""

from torch import nn

from .model.wavlm_demographics import WavLMWrapper


CHECKPOINT = "tiantiaf/wavlm-large-age-sex"


class VoxProfile(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = WavLMWrapper.from_pretrained(
            CHECKPOINT, apply_gradient_reversal=False
        )

    def forward(self, windows):
        age, _ = self.model(windows)
        return age.reshape(windows.shape[0]) * 100
