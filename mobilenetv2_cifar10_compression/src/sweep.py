"""Run the predefined eight-point quantization sweep and optionally log to W&B.

Each configuration starts from the same baseline checkpoint. Quantization is
simulated with dequantized FP32 tensors; the sweep does not use low-bit kernels.
"""

import argparse, json, os, torch
from train import seed_everything, run_epoch
from model import build_model
from data import make_loaders
import torch.nn as nn

def main(args):
    """Evaluate the predefined eight weight/activation bit-width pairs."""
    try:
        import wandb
        use_wandb = args.wandb
    except ImportError:
        wandb, use_wandb = None, False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader = make_loaders(args.data_dir, args.batch_size, args.num_workers)
    # Fixed eight-point design used for the assignment's comparison and W&B chart.
    configs = [
        (wb, ab) for wb, ab in [(4,4),(4,8),(6,4),(6,8),(8,4),(8,8),(4,6),(6,6)]
    ]
    results=[]
    for i,(wb,ab) in enumerate(configs):
        seed_everything(args.seed)
        ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
        a=ckpt["args"]
        model=build_model(a.get("num_classes",10),a.get("width_mult",1.0),a.get("dropout",0.2))
        model.load_state_dict(ckpt["model"]); model.to(device)
        # Start from the same saved baseline weights for each independent setting.
        # Apply custom weight quantization and activation hooks.
        from compression import quantize_model_weights, attach_activation_quantizers
        wr=quantize_model_weights(model,wb)
        aq,handles=attach_activation_quantizers(model,ab)
        criterion=nn.CrossEntropyLoss()
        # This is evaluation-only; current pipeline uses the test split for each setting.
        loss,acc=run_epoch(model,test_loader,criterion,device)
        for h in handles: h.remove()
        row={"run":i+1,"weight_bits":wb,"activation_bits":ab,"test_loss":loss,"test_accuracy":acc,
             "packed_weight_bytes":wr["compressed_weight_bytes"]}
        results.append(row); print(row)
        if use_wandb:
            with wandb.init(project=args.project,config=row,reinit=True):
                wandb.log(row)
    os.makedirs(args.output_dir,exist_ok=True)
    with open(os.path.join(args.output_dir,"sweep_results.json"),"w") as f: json.dump(results,f,indent=2)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True); p.add_argument("--data_dir",default="./data")
    p.add_argument("--output_dir",default="./outputs"); p.add_argument("--batch_size",type=int,default=128)
    p.add_argument("--num_workers",type=int,default=2); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--wandb",action="store_true"); p.add_argument("--project",default="mobilenetv2-cifar10-compression")
    main(p.parse_args())
