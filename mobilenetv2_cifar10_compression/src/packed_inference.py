"""Persistent packed-weight reference modules for storage-footprint experiments.

Packed weights are unpacked to temporary FP32 tensors for standard PyTorch
operators. This is not a native low-bit convolution or linear implementation.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _quantize_weight(weight: torch.Tensor, bits: int):
    """Create unsigned low-bit codes and affine parameters for one weight tensor."""
    if not 2 <= bits <= 8:
        raise ValueError("packed reference supports weight bits in [2, 8]")
    qmax = (1 << bits) - 1
    max_abs = weight.detach().abs().max().clamp_min(1e-12)
    scale = (2.0 * max_abs) / qmax
    zero_point = qmax // 2
    q = torch.round(weight.detach() / scale + zero_point).clamp(0, qmax).to(torch.int32)
    return q, scale.detach().to(torch.float32), int(zero_point)


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack flattened integer codes into a compact uint8 byte buffer."""
    vals = codes.detach().to("cpu", torch.int64).reshape(-1).tolist()
    out = bytearray()
    acc = 0
    nbits = 0
    mask = (1 << bits) - 1
    for v in vals:
        acc |= (int(v) & mask) << nbits
        nbits += bits
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8
    if nbits:
        out.append(acc & 0xFF)
    # One sentinel byte makes the vectorized cross-byte read safe.
    out.append(0)
    return torch.tensor(list(out), dtype=torch.uint8)


def _unpack_codes(packed: torch.Tensor, count: int, bits: int) -> torch.Tensor:
    """Recover floating-point integer codes from the packed byte buffer."""
    """Unpack bit-packed uint8 codes on the packed tensor's device."""
    device = packed.device
    bit_pos = torch.arange(count, device=device, dtype=torch.int64) * bits
    byte_idx = torch.div(bit_pos, 8, rounding_mode="floor")
    shift = bit_pos % 8
    data = packed.to(torch.int32)
    lo = data[byte_idx] >> shift
    hi = data[byte_idx + 1] << (8 - shift)
    mask = (1 << bits) - 1
    return (lo | hi).bitwise_and(mask).to(torch.float32)


class _PackedWeightMixin:
    def _init_packed_weight(self, weight: torch.Tensor, bits: int):
        """Register packed payload and quantization metadata as persistent buffers."""
        q, scale, zp = _quantize_weight(weight, bits)
        self.bits = int(bits)
        self.weight_shape = tuple(weight.shape)
        self.weight_numel = int(weight.numel())
        self.register_buffer("packed_weight", _pack_codes(q, bits), persistent=True)
        self.register_buffer("weight_scale", scale.reshape(()), persistent=True)
        self.register_buffer("weight_zero_point", torch.tensor(zp, dtype=torch.int32), persistent=True)

    def unpack_weight(self):
        """Unpack and dequantize the stored weight for a standard FP32 operation."""
        q = _unpack_codes(self.packed_weight, self.weight_numel, self.bits)
        w = (q - self.weight_zero_point.to(torch.float32)) * self.weight_scale
        return w.reshape(self.weight_shape)


class PackedConv2d(nn.Module, _PackedWeightMixin):
    def __init__(self, source: nn.Conv2d, bits: int):
        super().__init__()
        self.in_channels = source.in_channels
        self.out_channels = source.out_channels
        self.kernel_size = source.kernel_size
        self.stride = source.stride
        self.padding = source.padding
        self.dilation = source.dilation
        self.groups = source.groups
        self.padding_mode = source.padding_mode
        self._init_packed_weight(source.weight, bits)
        if source.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(source.bias.detach().clone(), requires_grad=False)

    def forward(self, x):
        # Temporary FP32 weight materialization happens on every forward call.
        weight = self.unpack_weight().to(device=x.device, dtype=x.dtype)
        bias = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
        if self.padding_mode != "zeros":
            x = F.pad(x, self._reversed_padding_repeated_twice(), mode=self.padding_mode)
            padding = (0, 0)
        else:
            padding = self.padding
        return F.conv2d(x, weight, bias, self.stride, padding, self.dilation, self.groups)

    def _reversed_padding_repeated_twice(self):
        # Same ordering as torch.nn.Conv2d's internal helper.
        p = self.padding
        if isinstance(p, str):
            raise NotImplementedError("string padding is not supported by PackedConv2d")
        if isinstance(p, int):
            return [p, p, p, p]
        return [p[1], p[1], p[0], p[0]]


class PackedLinear(nn.Module, _PackedWeightMixin):
    def __init__(self, source: nn.Linear, bits: int):
        super().__init__()
        self.in_features = source.in_features
        self.out_features = source.out_features
        self._init_packed_weight(source.weight, bits)
        if source.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(source.bias.detach().clone(), requires_grad=False)

    def forward(self, x):
        weight = self.unpack_weight().to(device=x.device, dtype=x.dtype)
        bias = None if self.bias is None else self.bias.to(device=x.device, dtype=x.dtype)
        return F.linear(x, weight, bias)


def replace_with_packed_weights(module: nn.Module, bits: int):
    """Recursively replace Conv2d/Linear modules with persistent packed variants."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            setattr(module, name, PackedConv2d(child, bits))
        elif isinstance(child, nn.Linear):
            setattr(module, name, PackedLinear(child, bits))
        else:
            replace_with_packed_weights(child, bits)
    return module


def model_storage_report(model: nn.Module):
    """Count persistent parameter and buffer bytes (not temporary forward tensors)."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return {
        "parameter_bytes": int(param_bytes),
        "buffer_bytes": int(buffer_bytes),
        "persistent_model_bytes": int(param_bytes + buffer_bytes),
        "persistent_model_mib": (param_bytes + buffer_bytes) / (1024 ** 2),
    }
