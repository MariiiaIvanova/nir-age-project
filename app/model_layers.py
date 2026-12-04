from enum import Enum
from typing import List, Union

import torch
from torch import nn
from torch.nn import functional as F


class TDNNSimple(nn.Module):
    # TDNN matching layer between framel level block and top-level layers

    def __init__(self, n_layers=1, in_ch=768, out_ch=1024):
        super().__init__()
        if n_layers > 1:
            self.model = nn.Sequential(
                *(
                    [
                        nn.Conv1d(
                            in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=True
                        ),
                        nn.GELU(),
                    ]
                    + sum(
                        [
                            [
                                nn.Conv1d(
                                    out_ch,
                                    out_ch,
                                    kernel_size=1,
                                    stride=1,
                                    padding=0,
                                    bias=True,
                                ),
                                nn.GELU(),
                            ]
                            for _ in range(n_layers - 1)
                        ]
                    )
                )
            )
        else:
            self.model = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=True),
                nn.ReLU(),
                nn.Conv1d(
                    out_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=True
                ),
            )

    def forward(self, x):
        x = self.model(x)
        return x


class StatPoolMode(Enum):
    # Statistics pooling mode

    M = 0
    V = 1
    MV = 2


class StatPoolLayer(nn.Module): ## Усредняет информацию по времени.
    # Statisctics pooling layer

    @classmethod
    def by_string_mode(cls, mode: str):
        mode = StatPoolMode[mode]
        return cls(mode)

    def __init__(self, stat_pool_mode: StatPoolMode, dim=-1):
        super(StatPoolLayer, self).__init__()

        self.mode = stat_pool_mode
        self.dim = dim

    def forward(self, x, **kwargs):
        mean_x = x.mean(self.dim)
        mean_x2 = x.pow(2).mean(self.dim)

        std_x = F.relu(mean_x2 - mean_x.pow(2)).sqrt()

        if self.mode == StatPoolMode.M:
            out = mean_x
        elif self.mode == StatPoolMode.V:
            out = std_x
        elif self.mode == StatPoolMode.MV:
            out = torch.cat([mean_x, std_x], dim=-1)
        else:
            raise ValueError('Operation\'s mode is incorrect')
        out = torch.flatten(out, 1)

        return out


class MaxoutLinear(nn.Module):
    # Maxout linear layer

    def __init__(self, *args, **kwargs):
        super().__init__()

        self.linear1 = nn.Linear(*args, **kwargs)
        self.linear2 = nn.Linear(*args, **kwargs)

    def forward(self, x):

        return torch.max(self.linear1(x), self.linear2(x))


class MaxoutSegmentLevel(nn.Module):
    # Segment level block

    def __init__(self, input_dim: Union[int, List[int]], output_dim: Union[int, List[int]], enable_batch_norm: bool, fixed: bool = False):
        super(MaxoutSegmentLevel, self).__init__()

        if isinstance(input_dim, int) and isinstance(output_dim, int):
            input_dim = [input_dim]
            output_dim = [output_dim]
        self.num_layers = len(input_dim)
        self.enable_batch_norm = enable_batch_norm
        self.layers = nn.ModuleList([])
        self.bn = nn.ModuleList([])
        self.fixed = fixed

        for idx in range(self.num_layers):
            self.layers.append(MaxoutLinear(input_dim[idx], output_dim[idx]))

            if self.enable_batch_norm:
                self.bn.append(nn.BatchNorm1d(output_dim[idx], affine=False))

    def forward(self, x, **kwargs):

        for idx in range(self.num_layers):
            x = self.layers[idx](x)

            if self.enable_batch_norm:
                x = self.bn[idx](x)

        return x


class RegAgeHead2(nn.Module):

    def __init__(self,
                 in_size: int,
                 middle_layer_size=1024,
                 out_features=1):
        super().__init__()

        self.linear = nn.Sequential(
                    nn.LayerNorm(in_size),
                    nn.Linear(in_size, middle_layer_size), nn.SiLU(),
                    nn.Dropout(0.2),
                    nn.Linear(middle_layer_size, 256),  nn.SiLU(),
                    nn.Linear(256, out_features)
                )

    def forward(self, x, labels=None):
        out = self.linear(x)
        return torch.clamp(out, 0.0, 100.0)
