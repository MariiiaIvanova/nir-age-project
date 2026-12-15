from pathlib import Path

from torch import nn

from extractors import build_extractor
from model_layers import MaxoutSegmentLevel, RegAgeHead2, StatPoolLayer, TDNNSimple


class AgeRegressorV2(nn.Module):
    def __init__(self, extractor, weights, parallel_encoder=False, embed_dim=512):
        super().__init__()
        self.parallel_encoder = parallel_encoder
        self.encoder = build_extractor(extractor, Path(weights))
        self.frame_level = TDNNSimple(n_layers=1, in_ch=self.encoder.output_dim, out_ch=1024)
        self.pooling = StatPoolLayer.by_string_mode("MV")
        self.segment_level = MaxoutSegmentLevel(
            input_dim=2048, output_dim=embed_dim, enable_batch_norm=True
        )
        self.head = RegAgeHead2(in_size=embed_dim, middle_layer_size=1024, out_features=1)

    def forward(self, wave):
        if self.parallel_encoder and self.training:
            features = nn.parallel.data_parallel(self.encoder, wave, device_ids=[0, 1])
        else:
            features = self.encoder(wave)
        frames = self.frame_level(features)
        pooled = self.pooling(frames)
        segment = self.segment_level(pooled) # убрать
        return self.head(segment).squeeze(-1) # pooled
