import argparse
import torch
import numpy as np
import os
from src.model import SmallUNet
from src.data_pipeline import load_map_csv

def save_map_csv(path, arr):
    np.savetxt(path, arr, delimiter=",")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--hotspot-thresh", type=float, default=1.5)
    parser.add_argument("--base", type=int, default=32, help="base channel count for SmallUNet to match checkpoint")
    parser.add_argument("--stats", default=None, help="optional stats npz for global normalization/denorm")
    parser.add_argument("--hotspot-percentile", type=float, default=None, help="percentile (0-100) to create hotspot mask from prediction")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SmallUNet(in_ch=1, out_ch=1, base=args.base).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    inp = load_map_csv(args.input_csv)
    if args.stats is not None:
        stats = np.load(args.stats)
        inp_n = (inp - float(stats["inp_mean"])) / (float(stats["inp_std"]) + 1e-8)
    else:
        inp_mean = inp.mean()
        inp_std = inp.std() + 1e-8
        inp_n = (inp - inp_mean) / inp_std
    x = torch.from_numpy(inp_n[np.newaxis, np.newaxis, ...]).to(device)
    with torch.no_grad():
        pred = model(x)
    pred = pred.cpu().numpy()[0,0,...]
    if args.stats is not None:
        stats = np.load(args.stats)
        pred_denorm = pred * (float(stats["tgt_std"]) + 1e-8) + float(stats["tgt_mean"])
        save_map_csv(os.path.join(args.output_dir, "pred_denorm.csv"), pred_denorm)
        mask = (pred_denorm > args.hotspot_thresh).astype(np.int32)
        save_map_csv(os.path.join(args.output_dir, "pred_hotspot_mask.csv"), mask)
        if args.hotspot_percentile is not None:
                pthr = float(np.percentile(pred_denorm, args.hotspot_percentile))
                pmin, pmax, pmean = float(pred_denorm.min()), float(pred_denorm.max()), float(pred_denorm.mean())
                print(f"Pred denorm summary: min={pmin:.6e}, max={pmax:.6e}, mean={pmean:.6e}")
                print(f"Using percentile={args.hotspot_percentile} => threshold={pthr:.6e}")
                pmask = (pred_denorm >= pthr).astype(np.int32)
                print(f"Percentile mask sum: {int(pmask.sum())} / {pmask.size}")
                save_map_csv(os.path.join(args.output_dir, f"pred_hotspot_mask_pct{int(args.hotspot_percentile)}.csv"), pmask)
    else:
        save_map_csv(os.path.join(args.output_dir, "pred_normalized.csv"), pred)
        mask = (pred > args.hotspot_thresh).astype(np.int32)
        save_map_csv(os.path.join(args.output_dir, "pred_hotspot_mask.csv"), mask)
        if args.hotspot_percentile is not None:
            pthr = float(np.percentile(pred, args.hotspot_percentile))
            pmin, pmax, pmean = float(pred.min()), float(pred.max()), float(pred.mean())
            print(f"Pred (norm) summary: min={pmin:.6e}, max={pmax:.6e}, mean={pmean:.6e}")
            print(f"Using percentile={args.hotspot_percentile} => threshold={pthr:.6e}")
            pmask = (pred >= pthr).astype(np.int32)
            print(f"Percentile mask sum (norm): {int(pmask.sum())} / {pmask.size}")
            save_map_csv(os.path.join(args.output_dir, f"pred_hotspot_mask_pct{int(args.hotspot_percentile)}.csv"), pmask)
    print("Saved outputs to", args.output_dir)

if __name__ == "__main__":
    main()
