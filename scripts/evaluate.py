import argparse
import torch
import numpy as np
from src.data_pipeline import IRMapDataset
from src.model import SmallUNet
from sklearn.metrics import f1_score, mean_absolute_error

def denormalize(x, mean, std):
    return x * (std + 1e-8) + mean

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stats", default="outputs/stats.npz")
    parser.add_argument("--percentiles", default="90,95,97,98,99,99.5")
    parser.add_argument("--base", type=int, default=32, help="base channel count for SmallUNet")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = IRMapDataset(args.data_dir, stats_path=args.stats)
    n = len(ds)
    n_train = int(0.8 * n)
    _, val_ds = torch.utils.data.random_split(ds, [n_train, n - n_train])

    m = SmallUNet(in_ch=1, out_ch=1, base=args.base).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    m.load_state_dict(ckpt["model_state"])
    m.eval()

    y_trues = []
    y_preds = []
    with torch.no_grad():
        for s in val_ds:
            inp = s["input"].to(device).unsqueeze(0)
            tgt = s["target"].to(device).unsqueeze(0)
            pred = m(inp)
            y_preds.append(pred.cpu().numpy()[0,0])
            y_trues.append(tgt.cpu().numpy()[0,0])
    stats = np.load(args.stats)
    tgt_mean = float(stats["tgt_mean"]); tgt_std = float(stats["tgt_std"])
    y_trues_raw = [denormalize(t, tgt_mean, tgt_std) for t in y_trues]
    y_preds_raw = [denormalize(p, tgt_mean, tgt_std) for p in y_preds]
    maes = [mean_absolute_error(t.ravel(), p.ravel()) for t,p in zip(y_trues_raw, y_preds_raw)]
    print("Validation MAE (mean over maps):", float(np.mean(maes)))

    # Find best percentile threshold for hotspot F1
    percentiles = [float(x) for x in args.percentiles.split(",")]
    best = {"p": None, "f1": -1}
    for perc in percentiles:
        y_true_mask = np.concatenate([(t > np.percentile(t, perc)).ravel().astype(int) for t in y_trues_raw])
        y_pred_mask = np.concatenate([(p > np.percentile(t, perc)).ravel().astype(int) for p,t in zip(y_preds_raw, y_trues_raw)])
        f1 = f1_score(y_true_mask, y_pred_mask, zero_division=0)
        print(f"Perc {perc}: F1={f1:.4f}")
        if f1 > best["f1"]:
            best = {"p": perc, "f1": f1}

    print("Best percentile threshold:", best)

if __name__ == "__main__":
    main()
