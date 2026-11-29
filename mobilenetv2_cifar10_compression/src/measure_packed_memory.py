"""Measure persistent storage and inference-time memory for FP32 vs packed weights.

The packed path materializes temporary FP32 weights during each forward pass,
so persistent-storage savings must not be confused with runtime peak-memory savings.
"""

"""Compare FP32 and persistent bit-packed-weight model memory at inference."""
import argparse, json, os, resource, time
import torch
from model import build_model
from data import make_loaders
from packed_inference import replace_with_packed_weights, model_storage_report


def rss_mib():
    """Return the process high-water resident-set size in MiB (Linux)."""
    # Linux ru_maxrss is KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@torch.no_grad()
def run_eval(model, loader, device, max_batches=20):
    """Measure accuracy, elapsed time, process RSS and CUDA allocator peaks."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    correct = total = 0
    start = time.time()
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    else:
        peak_alloc = peak_reserved = None
    return {
        "accuracy_percent_on_measured_batches": 100.0 * correct / max(total, 1),
        "samples_measured": total,
        "elapsed_seconds": time.time() - start,
        "cpu_peak_rss_mib_process_high_water_mark": rss_mib(),
        "gpu_peak_allocated_mib": peak_alloc,
        "gpu_peak_reserved_mib": peak_reserved,
    }


def main(args):
    """Compare FP32 and packed persistent storage using identical data settings."""
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["args"]
    _, test_loader = make_loaders(args.data_dir, args.batch_size, args.num_workers)

    fp32 = build_model(cfg.get("num_classes", 10), cfg.get("width_mult", 1.0), cfg.get("dropout", 0.2))
    fp32.load_state_dict(ckpt["model"])
    fp32.to(device)
    # Count persistent parameters and buffers separately from forward-time temporaries.
    fp32_storage = model_storage_report(fp32)
    fp32_runtime = run_eval(fp32, test_loader, device, args.max_batches)
    del fp32
    if device.type == "cuda":
        torch.cuda.empty_cache()

    packed = build_model(cfg.get("num_classes", 10), cfg.get("width_mult", 1.0), cfg.get("dropout", 0.2))
    packed.load_state_dict(ckpt["model"])
    # Replace Conv2d/Linear modules with packed-storage reference modules.
    replace_with_packed_weights(packed, args.weight_bits)
    packed.to(device)
    packed_storage = model_storage_report(packed)
    packed_runtime = run_eval(packed, test_loader, device, args.max_batches)

    result = {
        "device": str(device),
        "weight_bits": args.weight_bits,
        "note": "Persistent packed weights are stored in low-bit packed uint8 buffers. They are unpacked to FP32 temporary tensors for standard PyTorch convolution/linear operations. Biases and BatchNorm parameters remain FP32. Activation hooks are not a true low-bit activation execution path.",
        "fp32_persistent_storage": fp32_storage,
        "packed_persistent_storage": packed_storage,
        "persistent_storage_compression_ratio": fp32_storage["persistent_model_bytes"] / max(1, packed_storage["persistent_model_bytes"]),
        "fp32_runtime": fp32_runtime,
        "packed_runtime": packed_runtime,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--weight_bits", type=int, default=8)
    p.add_argument("--max_batches", type=int, default=20, help="Use 0 for the full test set")
    p.add_argument("--output", default="./outputs/packed_memory_report.json")
    p.add_argument("--cpu", action="store_true")
    main(p.parse_args())
