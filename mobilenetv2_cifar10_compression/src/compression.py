"""Custom affine fake quantization, packed-payload accounting and activation hooks.

No built-in PyTorch quantization APIs are used. The normal evaluation path
dequantizes values back to FP32 before standard operators execute.
"""

import math, torch

def quantize_tensor(x, bits):
    """Map a tensor to unsigned integer codes using symmetric range scaling.

    The returned codes are used for fake-quantization simulation and storage
    accounting; standard model operators still consume dequantized FP32 values.
    """
    if bits < 2 or bits > 16:
        raise ValueError("bits must be in [2, 16]")
    qmax = (1 << bits) - 1
    xmin, xmax = x.min(), x.max()
    # Use a symmetric range around zero, represented by unsigned codes plus a zero-point.
    max_abs = torch.maximum(xmin.abs(), xmax.abs()).clamp_min(1e-12)
    scale = (2.0 * max_abs) / qmax
    zero_point = qmax // 2
    q = torch.round(x / scale + zero_point).clamp(0, qmax).to(torch.int32)
    return q, scale.detach(), torch.tensor(zero_point, device=x.device, dtype=torch.int32)

def dequantize_tensor(q, scale, zero_point):
    """Convert integer quantization codes back to floating-point values."""
    return (q.to(torch.float32) - zero_point.to(torch.float32)) * scale

def pack_codes(codes, bits):
    """Pack flattened non-negative integer codes into uint8 bytes, little-endian bit order."""
    vals = codes.detach().to("cpu", torch.int64).reshape(-1).tolist()
    out = bytearray()
    acc, nbits = 0, 0
    mask = (1 << bits) - 1
    for value in vals:
        acc |= (int(value) & mask) << nbits
        nbits += bits
        while nbits >= 8:
            out.append(acc & 255)
            acc >>= 8
            nbits -= 8
    if nbits:
        out.append(acc & 255)
    return bytes(out)

def packed_nbytes(num_values, bits):
    """Return ideal payload bytes before scale/zero-point metadata overhead."""
    return math.ceil(num_values * bits / 8)

def quantize_dequantize(x, bits):
    """Apply fake quantization: quantize, then immediately dequantize."""
    q, scale, zp = quantize_tensor(x, bits)
    return dequantize_tensor(q, scale, zp)

def quantize_model_weights(model, bits):
    """Fake-quantize floating parameters in place and estimate packed storage.

    The report separates ideal integer payload from per-tensor metadata. It is
    not a measurement of the model's actual PyTorch runtime allocation.
    """
    """In-place fake-quantize floating weights for accuracy evaluation.
    Returns a detailed packed-storage accounting report (payload + per-tensor metadata).
    """
    total_params, packed_total, float_total, metadata_total = 0, 0, 0, 0
    layer_rows = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.is_floating_point() or p.numel() == 0:
                continue
            q, scale, zp = quantize_tensor(p.data, bits)
            p.data.copy_(dequantize_tensor(q, scale, zp))
            n = p.numel()
            payload = packed_nbytes(n, bits)
            # Store one float32 scale, one int32 zero point, and a small tensor header.
            metadata = 8 + 16
            total_params += n
            float_total += n * 4
            packed_total += payload
            metadata_total += metadata
            layer_rows.append({"tensor": name, "elements": n, "fp32_bytes": n*4,
                               "packed_bytes": payload, "metadata_bytes": metadata})
    return {"bits": bits, "elements": total_params, "fp32_weight_bytes": float_total,
            "packed_weight_bytes": packed_total, "metadata_bytes": metadata_total,
            "compressed_weight_bytes": packed_total + metadata_total,
            "layers": layer_rows}

class ActivationQuantizer:
    """Forward-hook callback that simulates activation quantize/dequantize."""

    def __init__(self, bits):
        self.bits = bits
        self.stats = []
    def __call__(self, module, inputs, output):
        # Hooks return dequantized FP32 outputs; no packed activation is retained.
        if isinstance(output, torch.Tensor) and output.is_floating_point():
            q, scale, zp = quantize_tensor(output, self.bits)
            self.stats.append({"shape": list(output.shape), "elements": output.numel(),
                               "fp32_bytes": output.numel()*4,
                               "quantized_bytes": packed_nbytes(output.numel(), self.bits)})
            return dequantize_tensor(q, scale, zp)
        return output

def attach_activation_quantizers(model, bits):
    """Attach the quantizer to leaf modules and return handles for cleanup."""
    quantizer = ActivationQuantizer(bits)
    handles = []
    # Quantize outputs of leaf modules; avoids recursively quantizing containers.
    for module in model.modules():
        if len(list(module.children())) == 0:
            handles.append(module.register_forward_hook(quantizer))
    return quantizer, handles

def activation_memory_report(stats):
    """Report the largest single observed leaf output, not total live memory."""
    """Peak single-layer output estimate, not total simultaneously-live allocator memory."""
    if not stats:
        return {"peak_fp32_bytes": 0, "peak_quantized_bytes": 0, "peak_layer": None}
    peak = max(stats, key=lambda x: x["fp32_bytes"])
    return {"peak_fp32_bytes": peak["fp32_bytes"],
            "peak_quantized_bytes": peak["quantized_bytes"],
            "peak_layer": peak["shape"]}

def mib(n): return n / (1024**2)
