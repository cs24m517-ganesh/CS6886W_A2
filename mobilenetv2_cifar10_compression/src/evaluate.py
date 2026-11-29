"""Evaluate baseline and custom weight/activation fake-quantization settings."""

import torch, torch.nn as nn
from model import build_model
from data import make_loaders
from compression import quantize_model_weights, attach_activation_quantizers, activation_memory_report, mib

@torch.no_grad()
def evaluate(model, loader, device):
    """Compute sample-weighted cross-entropy loss and top-1 accuracy."""
    model.eval(); correct = total = 0; loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += criterion(logits, y).item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item(); total += y.size(0)
    return {"accuracy": 100*correct/total, "loss": loss_sum/total}

def run_compression(checkpoint, data_dir="./data", batch_size=128, weight_bits=8,
                    activation_bits=8, num_workers=2):
    """Load a baseline checkpoint and evaluate one fake-quantized setting.

    Weight and activation values are quantize/dequantize simulated. Returned
    byte counts are representation estimates, not measured runtime savings.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    model = build_model(a.get("num_classes",10), a.get("width_mult",1.0), a.get("dropout",0.2))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    _, test_loader = make_loaders(data_dir, batch_size, num_workers)
    baseline = evaluate(model, test_loader, device)
    weight_report = quantize_model_weights(model, weight_bits)
    aq, handles = attach_activation_quantizers(model, activation_bits)
    compressed = evaluate(model, test_loader, device)
    for h in handles: h.remove()
    act_report = activation_memory_report(aq.stats)
    return {"baseline": baseline, "compressed": compressed,
            "weight": weight_report, "activation": act_report,
            "fp32_model_mib": mib(weight_report["fp32_weight_bytes"]),
            "compressed_weight_mib": mib(weight_report["compressed_weight_bytes"]),
            "weight_compression_ratio": weight_report["fp32_weight_bytes"]/max(1,weight_report["compressed_weight_bytes"]),
            "activation_compression_ratio": (act_report["peak_fp32_bytes"]/max(1,act_report["peak_quantized_bytes"]))}


if __name__ == "__main__":
    import argparse, json, os
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True); p.add_argument("--data_dir",default="./data")
    p.add_argument("--batch_size",type=int,default=128); p.add_argument("--weight_bits",type=int,default=8)
    p.add_argument("--activation_bits",type=int,default=8); p.add_argument("--num_workers",type=int,default=2)
    p.add_argument("--output",default="./outputs/compression_result.json")
    a=p.parse_args()
    result=run_compression(a.checkpoint,a.data_dir,a.batch_size,a.weight_bits,a.activation_bits,a.num_workers)
    os.makedirs(os.path.dirname(a.output) or ".",exist_ok=True)
    # Omit per-layer detail to keep the summary JSON compact; full detail remains in memory.
    result["weight"].pop("layers",None)
    with open(a.output,"w") as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
