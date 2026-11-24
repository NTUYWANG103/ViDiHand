"""The Wan2.1 control DiT (1.3B, 30 blocks) and the Wan2.1 VAE of ViDiHand."""

import math

import torch
import torch.nn as nn
from flash_attn import flash_attn_func

from vidihand_v1.archs.wan import (
    AttentionBlock, CausalConv3d, RMS_norm, Resample, ResidualBlock, WanAttentionBlock, WanLayerNorm, causal, rope_apply, rope_params,
    sinusoidal_embedding_1d,
)

ROPE_MAX_LEN = 1024


class Block(WanAttentionBlock):

    def self_attention(self, x, grid_sizes, freqs, dtype):
        a = self.self_attn
        b, s, n, d = *x.shape[:2], a.num_heads, a.head_dim
        q = rope_apply(a.norm_q(a.q(x.to(dtype))).view(b, s, n, d), grid_sizes, freqs)
        k = rope_apply(a.norm_k(a.k(x.to(dtype))).view(b, s, n, d), grid_sizes, freqs)
        v = a.v(x.to(dtype)).view(b, s, n, d)
        return a.o(flash_attn_func(q.to(dtype), k.to(dtype), v.to(dtype)).to(dtype).flatten(2))

    def forward(self, x, e, grid_sizes, freqs, context, dtype):
        e = (self.modulation + e).chunk(6, dim=1)
        y = self.self_attention((self.norm1(x) * (1 + e[1]) + e[0]).to(dtype), grid_sizes, freqs, dtype)
        x = x + y * e[2]
        x = x + self.cross_attn.cross(self.norm3(x), context, dtype, flash_attn_func)
        y = self.ffn((self.norm2(x) * (1 + e[4]) + e[3]).to(dtype))
        return x + y * e[5]


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size):
        super().__init__()
        self.norm = WanLayerNorm(dim)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.empty(1, 2, dim))

    def forward(self, x, e):
        e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        x = self.norm(x) * (1 + e[1]) + e[0]
        if self.head.weight.dtype != x.dtype:
            x = x.to(self.head.weight.dtype)
        return self.head(x)


class ControlBlock(Block):

    def __init__(self, dim, ffn_dim, num_heads, first):
        super().__init__(dim, ffn_dim, num_heads)
        if first:
            self.before_proj = nn.Linear(dim, dim)
        self.after_proj = nn.Linear(dim, dim)


class ControlDiT(nn.Module):

    def __init__(self):
        super().__init__()
        in_dim, control_dim, dim, ffn_dim, num_heads, num_layers, text_dim = 16, 96, 1536, 8960, 12, 30, 4096
        self.patch_size = (1, 2, 2)
        self.text_len, self.dim, self.freq_dim, self.out_dim = 512, dim, 256, 16
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.control_patch_embedding = nn.Conv3d(control_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(self.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(Block(dim, ffn_dim, num_heads) for _ in range(num_layers))
        self.control_blocks = nn.ModuleList(ControlBlock(dim, ffn_dim, num_heads, i == 0) for i in range(0, num_layers, 2))
        self.head = Head(dim, self.out_dim, self.patch_size)
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(ROPE_MAX_LEN, d - 4 * (d // 6)),
            rope_params(ROPE_MAX_LEN, 2 * (d // 6)),
            rope_params(ROPE_MAX_LEN, 2 * (d // 6)),
        ], dim=1)

    def forward(self, x, t, context, control, tap=None):
        dtype = x.dtype
        if self.freqs.device != self.patch_embedding.weight.device:
            self.freqs = self.freqs.to(self.patch_embedding.weight.device)
        x = self.patch_embedding(x)
        grid_sizes = torch.tensor([x.shape[2:]], dtype=torch.long)
        x = x.flatten(2).transpose(1, 2).contiguous()
        with torch.autocast("cuda", dtype=torch.float32):
            e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).float())
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        context = self.text_embedding(torch.cat([context, context.new_zeros(self.text_len - context.size(0), context.size(1))])[None])
        args = (e0, grid_sizes, self.freqs, context, dtype)
        c = self.control_patch_embedding(control[None]).flatten(2).transpose(1, 2).contiguous()
        hints = []
        for i, block in enumerate(self.control_blocks):
            if i == 0:
                c = block.before_proj(c.to(block.before_proj.weight.dtype)) + x
            c = block(c, *args)
            hints.append(block.after_proj(c.to(block.after_proj.weight.dtype)))
        for i, block in enumerate(self.blocks):
            x = block(x, *args)
            if i % 2 == 0:
                x = x + hints[i // 2]
            if i == tap:
                return x
        x = self.head(x, e)
        v = grid_sizes[0].tolist()
        u = torch.einsum("fhwpqrc->cfphqwr", x[0].view(*v, *self.patch_size, self.out_dim))
        return u.reshape(self.out_dim, *[i * j for i, j in zip(v, self.patch_size)])[None]


LATENT_MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
               0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
LATENT_STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
              3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]
Z_DIM = 16


class UpResample(Resample):

    def __init__(self, dim, mode):
        super().__init__(dim, mode)
        self.resample[1] = nn.Conv2d(dim, dim // 2, 3, padding=1)


class Encoder3d(nn.Module):

    def __init__(self):
        super().__init__()
        dim, z_dim, dim_mult, temporal_downsample = 96, 2 * Z_DIM, (1, 2, 4, 4), (False, True, True)
        dims = [dim * u for u in (1, *dim_mult)]
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)
        layers = []
        for i, (i_dim, o_dim) in enumerate(zip(dims[:-1], dims[1:])):
            layers += [ResidualBlock(i_dim, o_dim), ResidualBlock(o_dim, o_dim)]
            if i != len(dim_mult) - 1:
                layers.append(Resample(o_dim, "downsample3d" if temporal_downsample[i] else "downsample2d"))
        self.downsamples = nn.Sequential(*layers)
        self.middle = nn.Sequential(ResidualBlock(dims[-1], dims[-1]), AttentionBlock(dims[-1]), ResidualBlock(dims[-1], dims[-1]))
        self.head = nn.Sequential(RMS_norm(dims[-1], images=False), nn.SiLU(), CausalConv3d(dims[-1], z_dim, 3, padding=1))

    def forward(self, x, state):
        idx = [0]
        x = causal(self.conv1, x, state, idx)
        for layer in self.downsamples:
            x = layer(x, state, idx)
        for layer in self.middle:
            x = layer(x, state, idx) if isinstance(layer, ResidualBlock) else layer(x)
        for layer in self.head:
            x = causal(layer, x, state, idx) if isinstance(layer, CausalConv3d) else layer(x)
        return x


class Decoder3d(nn.Module):

    def __init__(self):
        super().__init__()
        dim, z_dim, dim_mult, temporal_upsample = 96, Z_DIM, (1, 2, 4, 4), (True, True, False)
        dims = [dim * u for u in (dim_mult[-1], *dim_mult[::-1])]
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = nn.Sequential(ResidualBlock(dims[0], dims[0]), AttentionBlock(dims[0]), ResidualBlock(dims[0], dims[0]))
        layers = []
        for i, (i_dim, o_dim) in enumerate(zip(dims[:-1], dims[1:])):
            i_dim = i_dim // 2 if i > 0 else i_dim
            layers += [ResidualBlock(i_dim, o_dim), ResidualBlock(o_dim, o_dim), ResidualBlock(o_dim, o_dim)]
            if i != len(dim_mult) - 1:
                layers.append(UpResample(o_dim, "upsample3d" if temporal_upsample[i] else "upsample2d"))
        self.upsamples = nn.Sequential(*layers)
        self.head = nn.Sequential(RMS_norm(dims[-1], images=False), nn.SiLU(), CausalConv3d(dims[-1], 3, 3, padding=1))

    def forward(self, x, state):
        idx = [0]
        x = causal(self.conv1, x, state, idx)
        for layer in self.middle:
            x = layer(x, state, idx) if isinstance(layer, ResidualBlock) else layer(x)
        for layer in self.upsamples:
            x = layer(x, state, idx)
        for layer in self.head:
            x = causal(layer, x, state, idx) if isinstance(layer, CausalConv3d) else layer(x)
        return x


class WanVAE21(nn.Module):
    """The Wan2.1 VAE: `encode` video [1, 3, T, H, W] in [-1, 1] to normalised latents, `decode` them back (one latent at a time)."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder3d()
        self.conv1 = CausalConv3d(2 * Z_DIM, 2 * Z_DIM, 1)
        self.conv2 = CausalConv3d(Z_DIM, Z_DIM, 1)
        self.decoder = Decoder3d()
        self.register_buffer("mean", torch.tensor(LATENT_MEAN), persistent=False)
        self.register_buffer("inv_std", 1.0 / torch.tensor(LATENT_STD), persistent=False)

    def encode(self, video):
        state = [None] * sum(isinstance(m, CausalConv3d) for m in self.encoder.modules())
        f = video.shape[2]
        chunks = [video[:, :, :1]] + [video[:, :, 1 + 4 * (i - 1):1 + 4 * i] for i in range(1, 1 + (f - 1) // 4)]
        out = torch.cat([self.encoder(chunk, state) for chunk in chunks], 2)
        mu = self.conv1(out).chunk(2, dim=1)[0]
        mean, inv_std = self.mean.to(video.dtype), self.inv_std.to(video.dtype)
        return (mu - mean.view(1, Z_DIM, 1, 1, 1)) * inv_std.view(1, Z_DIM, 1, 1, 1)

    def decode(self, z):
        mean, inv_std = self.mean.to(z.dtype), self.inv_std.to(z.dtype)
        x = self.conv2(z / inv_std.view(1, Z_DIM, 1, 1, 1) + mean.view(1, Z_DIM, 1, 1, 1))
        state = [None] * sum(isinstance(m, CausalConv3d) for m in self.decoder.modules())
        return torch.cat([self.decoder(x[:, :, i:i + 1], state) for i in range(z.shape[2])], 2).clamp_(-1, 1)
