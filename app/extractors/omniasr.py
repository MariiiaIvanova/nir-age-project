"""Frame features from Meta's OmniASR W2V 300M SSL checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _checkpoint_frontend(module, *args):
    if not module.training or not torch.is_grad_enabled():
        return module(*args)
    return checkpoint(module, *args, use_reentrant=False)


def _checkpoint_layer(module, frames, layout, cache):
    if not module.training or not torch.is_grad_enabled():
        return module(frames, layout, cache)

    # Recompute with a fresh cache, as in the original forward of this layer.
    def run_layer(inputs):
        return module(inputs, layout, type(cache)())

    return checkpoint(run_layer, frames, use_reentrant=False)


class OmniASRW2V300M(nn.Module):
    def __init__(self, weights, num_layers=None):
        super().__init__()
        from fairseq2.models.wav2vec2 import get_wav2vec2_model_hub
        from fairseq2.nn import BatchLayout
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

        hub = get_wav2vec2_model_hub()
        # The official omniASR_W2V_300M asset uses this fairseq2 architecture.
        config = hub.get_arch_config("large_lv60k")
        full_depth = config.encoder_config.num_encoder_layers
        depth = full_depth if num_layers is None else num_layers
        if not 1 <= depth <= full_depth:
            raise ValueError(f"OmniASR depth must be between 1 and {full_depth}")
        model = hub.load_custom_model(weights, config)
        self.output_dim = config.encoder_config.model_dim
        self.frontend = checkpoint_wrapper(model.encoder_frontend, checkpoint_fn=_checkpoint_frontend)
        self.encoder = model.encoder
        if depth < full_depth:
            self.encoder.layers = self.encoder.layers[:depth]
        for index, layer in enumerate(self.encoder.layers):
            self.encoder.layers[index] = checkpoint_wrapper(layer, checkpoint_fn=_checkpoint_layer)
        self.batch_layout = BatchLayout

    def forward(self, wave):
        wave = F.layer_norm(wave, (wave.shape[-1],))
        frames, layout = self.frontend(wave, self.batch_layout.of(wave))
        return self.encoder(frames, layout).transpose(1, 2)
