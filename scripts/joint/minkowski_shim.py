"""A pure-PyTorch implementation of the subset of MinkowskiEngine 0.5 (NVIDIA/MinkowskiEngine) that SparsePCGC's model
code uses, so SparsePCGC's released Python code and pretrained weights run without compiling MinkowskiEngine's C++/CUDA
extension (5 Nov 2026, learned_pcc_baseline.py / sparsepcgc_code.py). Install with `sys.modules["MinkowskiEngine"] =
minkowski_shim` before importing SparsePCGC.

Semantics follow the MinkowskiEngine source (commit 02fc608):
  kernel offsets   (kernel_region.hpp, coordinate_at, HYPER_CUBE): kernel index k -> per axis x, y, z (x fastest)
                   i = k % ks, k //= ks; offset = (i - ks // 2) * stride for odd ks, i * stride for even ks (0 .. ks - 1),
                   in units of the INPUT tensor stride for convolutions, of the OUTPUT stride for transposed ones;
  convolution      out[q] = bias + sum_k in[q + off_k] @ W_k on the output map (stride 1: the input map; stride > 1:
                   the strided map floor(c / (s * stride)) * (s * stride), CoordinateMapManager::stride, key (2s, tag));
                   a 1x1 stride-1 convolution is F @ W with W of shape (in, out), otherwise W is (volume, in, out);
  transposed conv  out[p + off_k] += in[p] @ W_k; expand_coordinates=True (generative) outputs every p + off_k
                   (stride_region), expand_coordinates=False the existing map with key (out stride, "")
                   (convolution_transpose_gpu.cu: out key (stride, "") is reused when it exists);
  max pooling      kernel = stride: every input coordinate to its strided parent, features max-reduced;
  pruning          the rows where mask is True, as a new map (new tag) at the same stride.
Keys are (tensor stride, tag): maps built from coordinates have tag "", strided maps inherit the tag of their source,
pruned / re-expanded maps get a fresh one, as in MinkowskiEngine.

Row order: every coordinate map is kept sorted by (z, y, x) (MinkowskiEngine leaves the order unspecified; this is the
order of SparsePCGC's own sort_sparse_tensor / array2vector), so an encoder and a decoder that build the same sets see
identical rows and compute bit-identical probabilities. Single batch (batch index 0), coordinates in [-2^20, 2^20).
Convolutions gather + GEMM per kernel offset and accumulate in kernel order (no atomics: deterministic).
"""
from __future__ import annotations

import types

import torch

_BIAS = 1 << 20


def _hash(C):
    """(N, 4) int coordinates (batch, x, y, z) -> int64 keys ordered by (z, y, x) (= SparsePCGC's array2vector order)."""
    C = C.long()
    return ((C[:, 3] + _BIAS) << 42) | ((C[:, 2] + _BIAS) << 21) | (C[:, 1] + _BIAS)


def _ints(v, n=3):
    if isinstance(v, (list, tuple)):
        assert len(set(int(x) for x in v)) == 1, f"anisotropic {v} not supported"
        return int(v[0])
    if isinstance(v, torch.Tensor):
        return _ints(v.tolist(), n)
    return int(v)


def _offsets(ks, unit, device):
    """MinkowskiEngine's HYPER_CUBE kernel offsets (volume, 3), x fastest, scaled by unit."""
    k = torch.arange(ks ** 3, device=device)
    idx = torch.stack([k % ks, (k // ks) % ks, k // (ks * ks)], 1)
    if ks % 2:
        idx = idx - ks // 2
    return (idx * unit).int()


class CoordinateMapKey(tuple):
    def __new__(cls, stride, tag=""):
        return super().__new__(cls, (int(stride), str(tag)))

    def get_key(self):
        return self

    @property
    def stride(self):
        return self[0]


class _Index:
    def __init__(self, C):
        self.keys, self.perm = torch.sort(_hash(C))

    def find(self, Cq):
        """row of each query coordinate in the map, -1 where absent"""
        if len(self.keys) == 0:
            return torch.full((len(Cq),), -1, dtype=torch.long, device=Cq.device)
        h = _hash(Cq)
        pos = torch.searchsorted(self.keys, h).clamp_(max=len(self.keys) - 1)
        return torch.where(self.keys[pos] == h, self.perm[pos], torch.full_like(pos, -1))


def _canonical(C):
    """unique rows sorted by (z, y, x) -> (C_sorted_unique, index of the first occurrence per row)"""
    h = _hash(C)
    hu, inv = torch.unique(h, sorted=True, return_inverse=True)
    first = torch.full((len(hu),), len(h), dtype=torch.long, device=C.device)
    first.scatter_reduce_(0, inv, torch.arange(len(h), device=C.device), "amin")
    return C[first], first


class CoordinateManager:
    def __init__(self, device):
        self.device = device
        self.maps, self._index, self._kmaps, self._n = {}, {}, {}, 0

    def new_key(self, stride):
        self._n += 1
        return CoordinateMapKey(stride, f"#{self._n}")

    def insert(self, C, stride, tag=""):
        key = CoordinateMapKey(stride, tag)
        if key in self.maps:
            key = self.new_key(stride)
        self.maps[key] = C
        return key

    def index(self, key):
        if key not in self._index:
            self._index[key] = _Index(self.maps[key])
        return self._index[key]

    def stride(self, key, s):
        """CoordinateMapManager::stride: (key.stride * s, key tag), created once from the source map."""
        out = CoordinateMapKey(key.stride * s, key[1])
        if out not in self.maps:
            C = self.maps[key].clone()
            t = key.stride * s
            C[:, 1:] = torch.div(C[:, 1:], t, rounding_mode="floor") * t
            self.maps[out] = _canonical(C)[0]
        return out

    def kernel_map(self, in_key, out_key, ks, transpose):
        """-> list over kernel offsets of the input row feeding each output row (-1: none)."""
        tag = (in_key, out_key, ks, transpose)
        if tag not in self._kmaps:
            Cout = self.maps[out_key]
            unit = out_key.stride if transpose else in_key.stride
            offs = _offsets(ks, unit, Cout.device)
            ix = self.index(in_key)
            sgn = -1 if transpose else 1
            km = []
            for o in offs:
                q = Cout.clone()
                q[:, 1:] += sgn * o
                km.append(ix.find(q))
            self._kmaps[tag] = km
        return self._kmaps[tag]


class SparseTensor:
    def __init__(self, features=None, coordinates=None, tensor_stride=1, coordinate_map_key=None,
                 coordinate_manager=None, device=None, **_):
        dev = torch.device(device) if device is not None else (
            coordinate_manager.device if coordinate_manager is not None else
            (coordinates.device if coordinates is not None else features.device))
        if coordinates is not None:
            C = coordinates.to(dev).int()
            assert (C[:, 0] == 0).all(), "single batch only"
            C, first = _canonical(C)
            F = features.to(dev)[first]
            self._manager = CoordinateManager(dev)
            self.coordinate_map_key = self._manager.insert(C, _ints(tensor_stride))
        else:
            assert coordinate_map_key is not None and coordinate_manager is not None
            self._manager, self.coordinate_map_key = coordinate_manager, coordinate_map_key
            F = features.to(dev)
            assert len(F) == len(self._manager.maps[coordinate_map_key])
        self._F = F

    # MinkowskiEngine's accessors
    @property
    def coordinate_manager(self):
        return self._manager

    @property
    def C(self):
        return self._manager.maps[self.coordinate_map_key]

    coordinates = C

    @property
    def F(self):
        return self._F

    features = F

    @property
    def tensor_stride(self):
        return [self.coordinate_map_key.stride] * 3

    @property
    def D(self):
        return 3

    @property
    def device(self):
        return self._F.device

    @property
    def shape(self):
        return self._F.shape

    @property
    def _batchwise_row_indices(self):
        return [torch.arange(len(self._F))]

    def __len__(self):
        return len(self._F)

    def _like(self, F):
        return SparseTensor(F, coordinate_map_key=self.coordinate_map_key, coordinate_manager=self._manager)

    def __add__(self, other):
        assert other.coordinate_map_key == self.coordinate_map_key and other._manager is self._manager
        return self._like(self._F + other._F)


def cat(*ts):
    if len(ts) == 1 and isinstance(ts[0], (list, tuple)):
        ts = ts[0]
    for t in ts[1:]:
        assert t.coordinate_map_key == ts[0].coordinate_map_key and t._manager is ts[0]._manager
    return ts[0]._like(torch.cat([t.F for t in ts], 1))


class MinkowskiReLU(torch.nn.Module):
    def __init__(self, inplace=False):
        super().__init__()

    def forward(self, x):
        return x._like(torch.relu(x.F))


def _gemm_sum_eval(F, kmap, W):
    Fp = torch.cat([F, F.new_zeros(1, F.shape[1])])           # row -1 -> zeros
    out = None
    for k, idx in enumerate(kmap):
        y = Fp[idx] @ W[k]
        out = y if out is None else out + y
    return out


class _GatherGemm(torch.autograd.Function):
    """training only: the same sum, saving F / W / the kernel map instead of the gathered neighbour matrices
    (the gathers are recomputed in backward)"""

    @staticmethod
    def forward(ctx, F, W, *kmap):
        ctx.save_for_backward(F, W, *kmap)
        return _gemm_sum_eval(F, kmap, W)

    @staticmethod
    def backward(ctx, g):
        F, W, *kmap = ctx.saved_tensors
        Fp = torch.cat([F, F.new_zeros(1, F.shape[1])])
        gF = torch.zeros_like(Fp) if ctx.needs_input_grad[0] else None
        gW = torch.zeros_like(W) if ctx.needs_input_grad[1] else None
        for k, idx in enumerate(kmap):
            if gW is not None:
                gW[k] = Fp[idx].t() @ g
            if gF is not None:
                gF.index_add_(0, idx.clamp(min=-1) % len(Fp), g @ W[k].t())
        return (gF[:-1] if gF is not None else None, gW, *([None] * len(kmap)))


def _gemm_sum(F, kmap, W):
    if torch.is_grad_enabled() and (F.requires_grad or W.requires_grad):
        return _GatherGemm.apply(F, W, *kmap)
    return _gemm_sum_eval(F, kmap, W)


class _ConvBase(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=-1, stride=1, dilation=1, bias=False,
                 expand_coordinates=False, dimension=3, transpose=False, **_):
        super().__init__()
        assert dimension == 3 and _ints(dilation) == 1
        self.ks, self.st, self.expand, self.transpose = _ints(kernel_size), _ints(stride), expand_coordinates, transpose
        self.use_mm = self.ks == 1 and self.st == 1 and not transpose
        shape = (in_channels, out_channels) if self.use_mm else (self.ks ** 3, in_channels, out_channels)
        self.kernel = torch.nn.Parameter(torch.empty(*shape))
        self.bias = torch.nn.Parameter(torch.empty(1, out_channels)) if bias else None


class MinkowskiConvolution(_ConvBase):
    def forward(self, x):
        if self.use_mm:
            out = x.F @ self.kernel
            key = x.coordinate_map_key
        else:
            m = x._manager
            key = x.coordinate_map_key if self.st == 1 else m.stride(x.coordinate_map_key, self.st)
            out = _gemm_sum(x.F, m.kernel_map(x.coordinate_map_key, key, self.ks, False), self.kernel)
        if self.bias is not None:
            out = out + self.bias
        return SparseTensor(out, coordinate_map_key=key, coordinate_manager=x._manager)


class MinkowskiConvolutionTranspose(_ConvBase):
    def __init__(self, *a, **kw):
        super().__init__(*a, transpose=True, **kw)

    def forward(self, x):
        m = x._manager
        s_out = x.coordinate_map_key.stride // self.st
        assert s_out * self.st == x.coordinate_map_key.stride
        if self.expand:
            offs = _offsets(self.ks, s_out, x.device)
            C = x.C[:, None, :].repeat(1, len(offs), 1)
            C[:, :, 1:] += offs[None]
            key = m.insert(_canonical(C.reshape(-1, 4))[0], s_out)
        else:
            key = CoordinateMapKey(s_out, "")
            assert key in m.maps, "no coordinate map at the output stride"
        out = _gemm_sum(x.F, m.kernel_map(x.coordinate_map_key, key, self.ks, True), self.kernel)
        if self.bias is not None:
            out = out + self.bias
        return SparseTensor(out, coordinate_map_key=key, coordinate_manager=m)


class MinkowskiMaxPooling(torch.nn.Module):
    def __init__(self, kernel_size=2, stride=2, dilation=1, dimension=3, **_):
        super().__init__()
        self.ks, self.st = _ints(kernel_size), _ints(stride)
        assert self.ks == self.st, "only kernel_size == stride pooling (a stride map)"

    def forward(self, x):
        m = x._manager
        key = m.stride(x.coordinate_map_key, self.st)
        t = key.stride
        P = x.C.clone()
        P[:, 1:] = torch.div(P[:, 1:], t, rounding_mode="floor") * t
        row = m.index(key).find(P)
        assert (row >= 0).all()
        out = x.F.new_zeros(len(m.maps[key]), x.F.shape[1])
        out.scatter_reduce_(0, row[:, None].expand_as(x.F), x.F, "amax", include_self=False)
        return SparseTensor(out, coordinate_map_key=key, coordinate_manager=m)


class MinkowskiPruning(torch.nn.Module):
    def forward(self, x, mask):
        mask = mask.to(x.device).bool()
        m = x._manager
        key = m.new_key(x.coordinate_map_key.stride)
        m.maps[key] = x.C[mask]                                   # a subset of a sorted map stays sorted
        return SparseTensor(x.F[mask], coordinate_map_key=key, coordinate_manager=m)


def _sparse_collate(coords, feats, dtype=torch.int32):
    C = torch.cat([torch.cat([torch.full((len(c), 1), b, dtype=dtype), torch.as_tensor(c).to(dtype)], 1)
                   for b, c in enumerate(coords)])
    return C, torch.cat([torch.as_tensor(f) for f in feats])


utils = types.SimpleNamespace(sparse_collate=_sparse_collate)
__version__ = "0.5.4-shim (pure PyTorch, ariadne scripts/joint/minkowski_shim.py)"
