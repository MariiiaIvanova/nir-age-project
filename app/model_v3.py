from pathlib import Path

from torch import nn

from extractors import build_extractor
from model_layers import RegAgeHead2, StatPoolLayer, TDNNSimple


class AgeRegressorV3(nn.Module):
    def __init__(self, extractor, weights, parallel_encoder=False, embed_dim=512, *, layers=None):
        super().__init__()
        self.parallel_encoder = parallel_encoder
        if layers is None:
            self.encoder = build_extractor(extractor, Path(weights))
        else:
            self.encoder = build_extractor(extractor, Path(weights), layers=layers)
        self.frame_level = TDNNSimple(n_layers=1, in_ch=self.encoder.output_dim, out_ch=1024)
        self.pooling = StatPoolLayer.by_string_mode("MV")
        self.head = RegAgeHead2(in_size=2048, middle_layer_size=1024, out_features=1)

    def forward(self, wave):
        if self.parallel_encoder and self.training:
            features = nn.parallel.data_parallel(self.encoder, wave, device_ids=[0, 1])
        else:
            features = self.encoder(wave)
        frames = self.frame_level(features)
        pooled = self.pooling(frames)
        return self.head(pooled).squeeze(-1)
