"""TAEHV encoder (https://github.com/madebyollin/taehv, MIT): a 1.5M-parameter stand-in for VAEEncoder that emits the same
normalised Wan2.2 latents. Encoder only, run on chunks of frames with each memory block's last frame carried over."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from utils.io import CHECKPOINTS

WEIGHTS_URL = "https://github.com/madebyollin/taehv/raw/main/taew2_2.pth"


def conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class MemBlock(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.conv = nn.Sequential(conv(2 * n, n), nn.ReLU(inplace=True), conv(n, n), nn.ReLU(inplace=True), conv(n, n))

    def forward(self, x, past):
        return F.relu(self.conv(torch.cat([x, past], 1)) + x)


class TPool(nn.Module):
    def __init__(self, n, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n * stride, n, 1, bias=False)

    def forward(self, x):
        return self.conv(x.reshape(-1, self.stride * x.shape[1], *x.shape[2:]))


class TAEHVEncoder(nn.Module):
    """uint8 video [T, H, W, 3] (T = 4k + 1) -> normalised latents [48, k + 1, H / 16, W / 16], like VAEEncoder."""

    def __init__(self, chunk=64):
        super().__init__()
        self.chunk = chunk  # frames per step, a multiple of 4
        stage = lambda stride: [TPool(64, stride), conv(64, 64, stride=2, bias=False), MemBlock(64), MemBlock(64), MemBlock(64)]
        self.encoder = nn.Sequential(conv(12, 64), nn.ReLU(inplace=True), *stage(2), *stage(2), *stage(1), conv(64, 48))
        state = torch.hub.load_state_dict_from_url(WEIGHTS_URL, str(CHECKPOINTS / "taehv"), map_location="cpu", weights_only=True)
        self.load_state_dict({k: v for k, v in state.items() if k.startswith("encoder.")})

    def forward(self, video, bar=None):
        device, n = self.encoder[0].weight.device, len(video)
        memory, latents = [None] * len(self.encoder), []
        for a in range(0, n + -n % 4, self.chunk):  # the last frame is repeated up to a multiple of 4
            ids = np.minimum(np.arange(a, min(a + self.chunk, n + -n % 4)), n - 1)
            x = torch.from_numpy(video[ids]).to(device).permute(0, 3, 1, 2).to(torch.bfloat16) / 255.0
            x = F.pixel_unshuffle(x, 2)
            for i, layer in enumerate(self.encoder):
                if isinstance(layer, MemBlock):
                    past = torch.cat([torch.zeros_like(x[:1]) if memory[i] is None else memory[i], x[:-1]])
                    memory[i] = x[-1:]
                    x = layer(x, past)
                else:
                    x = layer(x)
            latents.append(x.cpu())
            if bar is not None:
                bar.update(min(len(ids), n - a))
        return torch.cat(latents).transpose(0, 1)
