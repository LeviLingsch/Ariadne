"""SparsePCGC's dense point-cloud geometry codec (J. Wang, D. Ding, Z. Li, X. Feng, C. Cao, Z. Ma, "Sparse Tensor-Based
Multiscale Representation for Point Cloud Geometry Compression", IEEE TPAMI 2022; NJUVISION/SparsePCGC, MIT licence,
commit 696de11), re-implemented in PyTorch on minkowski_shim.py (5 Nov 2026).

Running the downloaded SparsePCGC code (and compiling MinkowskiEngine) was not allowed in this environment, so the parts
used here are re-written from the published source: module tree and parameter names follow models/{model, decoder,
autoencoder, resnet, entropy_model}.py exactly, so the published checkpoints (ckpts/dense, dense_1stage, dense_slne) load
with load_state_dict(strict=True) from torch.load(weights_only=True); the coder logic follows test/coder.py (BasicCoder,
LossyCoderDense) and data_utils/sparse_tensor.py (isin, istopk). Entropy coding: torchac 0.9.3 (encode_float_cdf /
decode_float_cdf), as in the original, with the same CDFs: binary occupancy cdf = [0, 1 - p, 1]; the SLNE latents with
the factorised EntropyBottleneck's pmf on [min, max] of the rounded latents (one range for all channels).
Every bitstream is DECODED again by the decoder-side computation (the probabilities recomputed from decoded data only).

Pieces (dense models, kernel 3, 32 channels, 3 Inception-ResNet layers per block):
  Lossless   PCCModel(stage=8, 'pooling'): max-pool to the parent scale, UpSampler8Stage codes the children's occupancy
             in 8 octant groups [0] [7] [1] [6] [5] [2] [3] [4], each conditioned on the groups already decoded
             (SOPA); repeated until <= 32 voxels remain, sent raw (int16).
  SR         PCCModel(stage=1, 'pooling'): UpSampler1Stage, one learned upsampling keeping the top-n voxels (n sent).
  SLNE (AE)  PCCModel(stage=1, 'ae'): AutoEncoder (two strided downsamplers -> 32-channel latents at 1/4 scale,
             EntropyBottleneck, transposed upsampler back to 1/2 scale features) + UpSampler1Stage with 32 input channels.
"""
from __future__ import annotations

import numpy as np
import torch

import minkowski_shim as ME

# ── modules (names = the published state dicts) ─────────────────────────────────────────────────────────────────────


class InceptionResNet(torch.nn.Module):
    def __init__(self, channels, kernel_size=3, dimension=3):
        super().__init__()
        h = channels // 2
        conv = lambda i, o, k: ME.MinkowskiConvolution(i, o, kernel_size=k, stride=1, bias=True, dimension=3)  # noqa
        self.conv0_0, self.conv0_1 = conv(channels, h, kernel_size), conv(h, h, kernel_size)
        self.conv1_0, self.conv1_1, self.conv1_2 = conv(channels, h, 1), conv(h, h, kernel_size), conv(h, h, 1)
        self.relu = ME.MinkowskiReLU(inplace=True)

    def forward(self, x):
        out0 = self.conv0_1(self.relu(self.conv0_0(x)))
        out1 = self.conv1_2(self.relu(self.conv1_1(self.relu(self.conv1_0(x)))))
        return ME.cat(out0, out1) + x


class ResNetBlock(torch.nn.Module):
    def __init__(self, channels=32, kernel_size=3, block_layers=3, dimension=3):
        super().__init__()
        self.layers = torch.nn.ModuleList([InceptionResNet(channels, kernel_size) for _ in range(block_layers)])

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer(out)
        if len(self.layers) > 1:
            out = out + x
        return out


def _conv(i, o, k, s=1):
    return ME.MinkowskiConvolution(i, o, kernel_size=k, stride=s, bias=True, dimension=3)


class UpSampler(torch.nn.Module):
    def __init__(self, in_channels=1, channels=32, out_channels=32, kernel_size=3, block_layers0=3, block_layers1=3,
                 expand_coordinates=True):
        super().__init__()
        self.block0 = torch.nn.Sequential(_conv(in_channels, channels, kernel_size), ME.MinkowskiReLU(),
                                          ResNetBlock(channels, kernel_size, block_layers0))
        self.deconv = ME.MinkowskiConvolutionTranspose(channels, channels, kernel_size=2, stride=2,
                                                       expand_coordinates=expand_coordinates, bias=True, dimension=3)
        self.block1 = torch.nn.Sequential(ResNetBlock(channels, kernel_size, block_layers1),
                                          _conv(channels, out_channels, kernel_size))
        self.relu = ME.MinkowskiReLU()

    def forward(self, x):
        return self.block1(self.relu(self.deconv(self.block0(x))))


class Classifier(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv0, self.conv1, self.conv2 = _conv(channels, channels, 1), _conv(channels, channels, 1), _conv(channels, 1, 1)
        self.relu = ME.MinkowskiReLU()

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(self.relu(self.conv0(x)))))


def make_block(in_channels=32, channels=32, out_channels=32, kernel_size=3, block_layers=3):
    return torch.nn.Sequential(_conv(in_channels, channels, kernel_size), ME.MinkowskiReLU(),
                               ResNetBlock(channels, kernel_size, block_layers), _conv(channels, out_channels, kernel_size))


class UpSampler1Stage(torch.nn.Module):
    def __init__(self, in_channels=1, channels=32, kernel_size=3, block_layers=3):
        super().__init__()
        self.upsampler = UpSampler(in_channels, channels, channels, kernel_size, block_layers, block_layers)
        self.classifier = Classifier(channels)
        self.pruning = ME.MinkowskiPruning()

    def forward(self, x_low, x_high=None):
        """training: occupancy logits of the expanded children -> [out_cls]"""
        return [self.classifier(self.upsampler(x_low))]

    @torch.no_grad()
    def upsample(self, x_low, num_points):
        out = self.upsampler(x_low)
        out_cls = self.classifier(out)
        out = self.pruning(out, istopk(out_cls, num_points))
        return ones_like_map(out)


OCTANT_GROUPS = [[0], [7], [1], [6], [5], [2], [3], [4]]


class UpSampler8Stage(torch.nn.Module):
    def __init__(self, in_channels=1, channels=32, kernel_size=3, block_layers=3, stage=8):
        super().__init__()
        assert stage == 8
        self.block_in = torch.nn.Sequential(
            make_block(in_channels, channels, channels, kernel_size, block_layers),
            ME.MinkowskiConvolutionTranspose(channels, channels, kernel_size=2, stride=2, expand_coordinates=True,
                                             bias=True, dimension=3))
        self.block_list = torch.nn.ModuleList([make_block(channels, channels, channels, kernel_size, block_layers)
                                               for _ in range(stage)])
        self.classifier = Classifier(channels)
        self.pruning = ME.MinkowskiPruning()

    def split(self, x):
        octant = ((x.C[:, 1:] % 2) * torch.tensor([1, 2, 4], device=x.device)).sum(1)
        return [self.pruning(x, torch.isin(octant, torch.tensor(g, device=x.device))) for g in OCTANT_GROUPS]

    @staticmethod
    def concat(x0, x1):
        return ME.SparseTensor(features=torch.cat([x0.F, x1.F]), coordinates=torch.cat([x0.C, x1.C]),
                               tensor_stride=x0.tensor_stride, device=x0.device)

    def _stage(self, block, x_in, siblings):
        inputs = x_in if siblings is None else self.concat(siblings, x_in)
        out = block(inputs)
        x_out = out if siblings is None else self.pruning(out, isin(out.C, x_in.C))
        return out, self.classifier(x_out)

    def forward(self, x_low, x_high):
        """training (the original's forward): the 8 groups' occupancy logits, each conditioned on the true earlier
        groups -> list of out_cls"""
        slices = self.split(self.block_in(x_low))
        out, cls = None, []
        for block, x_in in zip(self.block_list, slices):
            out, out_cls = self._stage(block, x_in, out)
            cls.append(out_cls)
            out = self.pruning(out, isin(out.C, x_high.C))
        return cls

    @torch.no_grad()
    def encode(self, x_low, x_high, coder):
        """-> packed bitstream (bytes) of the 8 octant groups' occupancy, + ideal code length (bits)"""
        slices = self.split(self.block_in(x_low))
        out, streams, ideal = None, [], 0.0
        for block, x_in in zip(self.block_list, slices):
            out, out_cls = self._stage(block, x_in, out)
            prob = torch.sigmoid(out_cls.F).detach().cpu()
            occ = isin(out_cls.C, x_high.C).short().cpu()
            b, ib = coder.encode_binary(prob, occ)
            streams.append(b)
            ideal += ib
            out = self.pruning(out, isin(out.C, x_high.C))
        return pack(streams), ideal

    @torch.no_grad()
    def decode(self, x_low, bitstream, coder):
        slices = self.split(self.block_in(x_low))
        out = None
        for block, x_in, b in zip(self.block_list, slices, unpack(bitstream)):
            prev = out
            out, out_cls = self._stage(block, x_in, prev)
            occ = coder.decode_binary(torch.sigmoid(out_cls.F).detach().cpu(), b)
            gt = self.pruning(out_cls, occ.bool())
            keep = isin(out.C, gt.C)
            if prev is not None:
                keep = keep | isin(out.C, prev.C)
            out = self.pruning(out, keep)
        return ones_like_map(out)


class DownSampler(torch.nn.Module):
    def __init__(self, in_channels=1, channels=32, out_channels=32, block_layers0=0, block_layers1=0, kernel_size=3):
        super().__init__()
        self.block0 = torch.nn.Sequential(_conv(in_channels, channels, 3), ME.MinkowskiReLU(),
                                          ResNetBlock(channels, kernel_size, block_layers0))
        self.conv = _conv(channels, channels, 2, 2)
        self.block1 = torch.nn.Sequential(ResNetBlock(channels, kernel_size, block_layers1),
                                          _conv(channels, out_channels, 3))
        self.relu = ME.MinkowskiReLU()

    def forward(self, x):
        return self.block1(self.relu(self.conv(self.block0(x))))


class EntropyBottleneck(torch.nn.Module):
    """Balle et al.'s factorised prior as in SparsePCGC's entropy_model.py (inference: 'symbols' = rounding)."""

    def __init__(self, channels, init_scale=8, filters=(3, 3, 3)):
        super().__init__()
        self._likelihood_bound = 1e-9
        self._filters = tuple(int(f) for f in filters)
        filters = (1,) + self._filters + (1,)
        self._matrices, self._biases, self._factors = (torch.nn.ParameterList() for _ in range(3))
        for i in range(len(self._filters) + 1):
            self.matrix = torch.nn.Parameter(torch.empty(channels, filters[i + 1], filters[i]))
            self._matrices.append(self.matrix)
            self.bias = torch.nn.Parameter(torch.empty(channels, filters[i + 1], 1))
            self._biases.append(self.bias)
            self.factor = torch.nn.Parameter(torch.empty(channels, filters[i + 1], 1))
            self._factors.append(self.factor)

    def _logits_cumulative(self, inputs):
        logits = inputs
        for i in range(len(self._filters) + 1):
            logits = torch.matmul(torch.nn.functional.softplus(self._matrices[i]), logits) + self._biases[i]
            logits = logits + torch.tanh(self._factors[i]) * torch.tanh(logits)
        return logits

    def _likelihood(self, inputs):
        """inputs (points, channels) -> likelihood of the unit bin around each value, (points, channels)"""
        x = inputs.permute(1, 0).contiguous()
        shape = x.size()
        x = x.view(shape[0], 1, -1).to(self.matrix.device)
        lower = self._logits_cumulative(x - 0.5)
        upper = self._logits_cumulative(x + 0.5)
        sign = -torch.sign(lower + upper).detach()
        lik = torch.abs(torch.sigmoid(sign * upper) - torch.sigmoid(sign * lower))
        return lik.view(shape).permute(1, 0)

    def _cdf(self, min_v, max_v, channels):
        symbols = torch.arange(min_v, max_v + 1).reshape(-1, 1).repeat(1, channels)
        pmf = torch.clamp(self._likelihood(symbols), min=self._likelihood_bound).permute(1, 0)   # (channels, L)
        cdf = torch.cat([torch.zeros(channels, 1, device=pmf.device), pmf.cumsum(-1)], -1).clamp(max=1.0)
        return cdf, pmf

    @torch.no_grad()
    def compress(self, inputs, coder):
        values = torch.round(inputs)
        min_v, max_v = float(values.min()), float(values.max())
        cdf, pmf = self._cdf(min_v, max_v, values.shape[-1])
        sym = (values - min_v).to(torch.int16).cpu()
        out_cdf = cdf.unsqueeze(0).repeat(len(sym), 1, 1).detach().cpu()
        strings = coder.encode_cdf(out_cdf, sym)
        ideal = float(-torch.log2(torch.gather(pmf.unsqueeze(0).expand(len(sym), -1, -1).cpu(), 2,
                                               sym.long().unsqueeze(-1))).sum())
        return strings, min_v, max_v, ideal

    @torch.no_grad()
    def decompress(self, strings, min_v, max_v, n, channels, coder):
        cdf, _ = self._cdf(min_v, max_v, channels)
        out_cdf = cdf.unsqueeze(0).repeat(n, 1, 1).detach().cpu()
        return coder.decode_cdf(out_cdf, strings).float() + min_v


class AutoEncoder(torch.nn.Module):
    def __init__(self, in_channels=1, channels=32, out_channels=32, block_layers=3, kernel_size=3):
        super().__init__()
        self.downsampler0 = DownSampler(in_channels, channels, channels * 2, block_layers, block_layers, kernel_size)
        self.downsampler1 = DownSampler(channels * 2, channels * 2, out_channels, 0, block_layers, kernel_size)
        self.upsampler0 = UpSampler(out_channels, channels * 2, channels, kernel_size, block_layers, 0,
                                    expand_coordinates=False)
        self.entropy_bottleneck = EntropyBottleneck(out_channels)

    def forward(self, x):
        """training (the original's forward, quantize_mode 'noise'): -> (1/2-scale features, latent likelihoods)"""
        x_low = self.downsampler0(x)
        latent = self.downsampler1(x_low)
        q = latent.F + torch.empty_like(latent.F).uniform_(-0.5, 0.5)
        lik = torch.clamp(self.entropy_bottleneck._likelihood(q), min=self.entropy_bottleneck._likelihood_bound)
        latent = ME.SparseTensor(q, coordinate_map_key=latent.coordinate_map_key,
                                 coordinate_manager=latent.coordinate_manager)
        return self.upsampler0(latent), lik

    @torch.no_grad()
    def encode(self, x, coder):
        """-> (the 1/2-scale map with unit features, bitstream of the latents, ideal bits)"""
        x_low = self.downsampler0(x)
        latent = self.downsampler1(x_low)                    # rows in canonical (z, y, x) order = sort_sparse_tensor
        strings, min_v, max_v, ideal = self.entropy_bottleneck.compress(latent.F, coder)
        head = (np.array(latent.F.shape, np.int32).tobytes() + np.array([min_v], np.int32).tobytes()
                + np.array([max_v], np.int32).tobytes())
        return ones_like_map(x_low), head + strings, ideal + 8 * len(head)

    @torch.no_grad()
    def decode(self, x_low, bitstream, coder):
        shape = np.frombuffer(bitstream[:8], np.int32)
        min_v, max_v = float(np.frombuffer(bitstream[8:12], np.int32)[0]), float(np.frombuffer(bitstream[12:16], np.int32)[0])
        feats = self.entropy_bottleneck.decompress(bitstream[16:], min_v, max_v, int(shape[0]), int(shape[1]), coder)
        latent = ME.MinkowskiMaxPooling(kernel_size=2, stride=2, dimension=3)(x_low)
        assert len(latent) == len(feats)
        latent = ME.SparseTensor(feats.to(latent.device), coordinate_map_key=latent.coordinate_map_key,
                                 coordinate_manager=latent.coordinate_manager)
        return self.upsampler0(latent)


class PCCModel(torch.nn.Module):
    def __init__(self, channels=32, kernel_size=3, block_layers=3, stage=8, enc_type="pooling"):
        super().__init__()
        self.enc_type = enc_type
        if enc_type == "pooling":
            self.downsampler = ME.MinkowskiMaxPooling(kernel_size=2, stride=2, dimension=3)
            latent = 1
        else:
            self.downsampler = AutoEncoder(1, channels, channels, block_layers, kernel_size)
            latent = channels
        up = UpSampler1Stage if stage == 1 else UpSampler8Stage
        self.upsampler = up(latent, channels, kernel_size, block_layers) if stage == 1 else \
            up(latent, channels, kernel_size, block_layers, stage)


# ── helpers (data_utils/sparse_tensor.py) ──────────────────────────────────────────────────────────────────────────


def isin(data, ground_truth):
    if len(ground_truth) == 0:
        return torch.zeros(len(data), dtype=torch.bool, device=data.device)
    return torch.isin(ME._hash(data), ME._hash(ground_truth.to(data.device)))


def istopk(x, n):
    k = int(min(len(x), n))
    _, idx = torch.topk(x.F.squeeze(-1).detach().cpu(), k)        # the original's CPU topk
    mask = torch.zeros(len(x), dtype=torch.bool)
    mask[idx] = True
    return mask.to(x.device)


def ones_like_map(x):
    return ME.SparseTensor(torch.ones(len(x), 1, device=x.device), coordinate_map_key=x.coordinate_map_key,
                           coordinate_manager=x.coordinate_manager)


def pack(streams):
    return (np.array(len(streams), np.uint32).tobytes() + np.array([len(b) for b in streams], np.uint32).tobytes()
            + b"".join(streams))


def unpack(b):
    n = int(np.frombuffer(b[:4], np.uint32)[0])
    lens = np.frombuffer(b[4:4 + 4 * n], np.uint32)
    out, s = [], 4 + 4 * n
    for ln in lens:
        out.append(b[s:s + int(ln)])
        s += int(ln)
    return out


def sparse(Q, device, stride=1):
    C = torch.cat([torch.zeros(len(Q), 1, dtype=torch.int32), torch.as_tensor(np.asarray(Q), dtype=torch.int32)], 1)
    return ME.SparseTensor(features=torch.ones(len(Q), 1), coordinates=C, tensor_stride=stride, device=device)


class TorchacCoder:
    """torchac 0.9.3 with the original's CDFs; ideal code lengths alongside"""

    def __init__(self):
        import torchac
        self.tac = torchac

    @staticmethod
    def _bcdf(prob):
        return torch.cat([torch.zeros_like(prob), 1 - prob, torch.ones_like(prob)], -1)

    def encode_binary(self, prob, occ):
        pt = torch.where(occ.bool().unsqueeze(-1), prob, 1 - prob)
        return self.tac.encode_float_cdf(self._bcdf(prob), occ), float(-torch.log2(pt).sum())

    def decode_binary(self, prob, b):
        return self.tac.decode_float_cdf(self._bcdf(prob), b)

    def encode_cdf(self, cdf, sym):
        return self.tac.encode_float_cdf(cdf, sym, check_input_bounds=True)

    def decode_cdf(self, cdf, b):
        return self.tac.decode_float_cdf(cdf, b)


# ── the codec (test/coder.py BasicCoder + LossyCoderDense) ─────────────────────────────────────────────────────────


class SparsePCGC:
    MIN_NUM = 32

    def __init__(self, ckpts, device):
        self.dev = device
        self.coder = TorchacCoder()

        def load(stage, enc_type, d):
            m = PCCModel(stage=stage, enc_type=enc_type).to(device)
            sd = torch.load(f"{ckpts}/{d}/epoch_last.pth", map_location=device, weights_only=True)["model"]
            m.load_state_dict(sd, strict=True)
            return m.eval()
        self.model = load(8, "pooling", "dense")
        self.model_sr = load(1, "pooling", "dense_1stage")
        self.model_ae = load(1, "ae", "dense_slne")

    # lossless (BasicCoder)
    @torch.no_grad()
    def encode_lossless(self, x):
        streams, ideal = [], 0.0
        while len(x) > self.MIN_NUM:
            x_low = self.model.downsampler(x)
            b, ib = self.model.upsampler.encode(x_low, x, self.coder)
            streams.append(b)
            ideal += 8 * (4 + 4 * 8) + ib                    # the 8-group packing header + the streams' ideal bits
            x = ME.SparseTensor(features=torch.ones(len(x_low), 1), coordinates=torch.div(
                x_low.C, 2, rounding_mode="floor"), device=self.dev)
        coords = x.C[:, 1:].cpu().numpy().astype(np.int16)
        mn = coords.min(0)
        raw = np.array(mn, np.int16).tobytes() + (coords - mn).astype(np.int16).tobytes()
        streams.append(raw)
        return streams, ideal + 8 * len(raw)

    @torch.no_grad()
    def decode_lossless(self, streams):
        streams = streams[::-1]
        c = np.frombuffer(streams[0], np.int16).reshape(-1, 3).astype(np.int64)
        x = sparse(c[1:] + c[0], self.dev)
        for b in streams[1:]:
            x = ME.SparseTensor(features=x.F, coordinates=x.C * 2, tensor_stride=2, device=self.dev)
            x = self.model.upsampler.decode(x, b, self.coder)
        return x

    @staticmethod
    def packed_bits(streams):
        return 8 * (4 + 4 * len(streams) + sum(len(b) for b in streams))

    # lossy (LossyCoderDense)
    @torch.no_grad()
    def downscale(self, x, scale_ae, scale_sr):
        counts, bae, iae = [], None, 0.0
        for _ in range(scale_sr):
            counts.append(len(x))
            x = self.model_sr.downsampler(x)
            x = ME.SparseTensor(features=torch.ones(len(x), 1), coordinates=torch.div(x.C, 2, rounding_mode="floor"),
                                device=self.dev)
        if scale_ae:
            counts.append(len(x))
            x, bae, iae = self.model_ae.downsampler.encode(x, self.coder)
            x = ME.SparseTensor(features=torch.ones(len(x), 1), coordinates=torch.div(x.C, 2, rounding_mode="floor"),
                                device=self.dev)
        return x, bae, iae, counts

    @torch.no_grad()
    def upscale(self, x, bae, counts, rho=1.0):
        """rho: each upsampling keeps the top rho * n voxels (n = the sent count; istopk's rho, the authors' default 1;
        PCGCv2's decoder exposes the same knob): a decoder-side setting, no bits"""
        counts = counts[::-1]
        if bae is not None:
            x = ME.SparseTensor(features=x.F, coordinates=x.C * 2, tensor_stride=2, device=self.dev)
            x = self.model_ae.downsampler.decode(x, bae, self.coder)
            x = self.model_ae.upsampler.upsample(x, rho * counts[0])
            counts = counts[1:]
        for n in counts:
            x = ME.SparseTensor(features=x.F, coordinates=x.C * 2, tensor_stride=2, device=self.dev)
            x = self.model_sr.upsampler.upsample(x, rho * n)
        return x
