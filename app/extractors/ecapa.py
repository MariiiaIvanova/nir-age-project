"""SpeechBrain VoxCeleb ECAPA: waveform -> frame features before pooling.

Expects a local, full embedding_model.ckpt from spkrec-ecapa-voxceleb.
No downloads or speaker classifier; all retained ECAPA blocks are trainable.
The caller supplies mono 16 kHz audio after the common VAD/window processing.
"""
from pathlib import Path

import torch
from torch import nn


class EcapaTDNN(nn.Module):
    output_dim = 3072

    def __init__(self, weights):
        super().__init__()
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f'ECAPA requires local embedding_model.ckpt: {weights}')
        try:
            from speechbrain.lobes.features import Fbank
            from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
            from speechbrain.processing.features import InputNormalization
        except ImportError as exc:
            raise ImportError('ecapa_tdnn requires SpeechBrain in the selected Python environment') from exc

        self.features = Fbank(
            sample_rate=16000, n_fft=400, win_length=25, hop_length=10,
            n_mels=80, f_min=0, f_max=8000, filter_shape='triangular',
            deltas=False, context=False, requires_grad=False, param_rand_factor=0.,
        )
        self.normalization = InputNormalization(
            norm_type='sentence', mean_norm=True, std_norm=False,
        )
        encoder = ECAPA_TDNN(
            input_size=80, channels=[1024, 1024, 1024, 1024, 3072],
            kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
            attention_channels=128, lin_neurons=192, res2net_scale=8,
            se_channels=128, global_context=True, groups=[1, 1, 1, 1, 1],
        )
        state = torch.load(weights, map_location='cpu', weights_only=True)
        encoder.load_state_dict(state, strict=True)
        # Validate the complete checkpoint before retaining only the frame encoder.
        self.blocks = encoder.blocks
        self.mfa = encoder.mfa

    def forward(self, wave):
        if wave.ndim != 2:
            raise ValueError('ECAPA expects waveform [batch, samples] at 16 kHz')
        if self.training and getattr(self, '_is_replica', False):
            raise RuntimeError('ECAPA training with --parallel-encoder is not supported: internal BatchNorm needs a separately validated multi-GPU policy')
        x = self.features(wave)  # [B, frames, 80]
        # Every window is full length after common repeat padding. The original
        # speech duration is used by evaluation weights, not this normalization.
        lengths = wave.new_ones(wave.shape[0])
        x = self.normalization(x, lengths).transpose(1, 2)
        x = self.blocks[0](x)
        outputs = []
        for block in self.blocks[1:]:
            x = block(x, lengths=lengths)
            outputs.append(x)
        return self.mfa(torch.cat(outputs, dim=1))  # [B, 3072, frames]
