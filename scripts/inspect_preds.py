import argparse
import numpy as np
from math import sqrt

try:
    from sklearn.metrics import f1_score
    _has_sklearn = True
except Exception:
    _has_sklearn = False


def load_csv(path):
    return np.loadtxt(path, delimiter=",")


def binary_f1(y_true, y_pred):
    if _has_sklearn:
        return f1_score(y_true.flatten().astype(int), y_pred.flatten().astype(int))
    # fallback
    y_true = y_true.flatten().astype(int)
    y_pred = y_pred.flatten().astype(int)
    tp = int(((y_true==1) & (y_pred==1)).sum())
    fp = int(((y_true==0) & (y_pred==1)).sum())
    fn = int(((y_true==1) & (y_pred==0)).sum())
    prec = tp / (tp+fp) if (tp+fp)>0 else 0.0
    rec = tp / (tp+fn) if (tp+fn)>0 else 0.0
    return 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True)
    p.add_argument("--true", required=True)
    p.add_argument("--mask", required=True)
    p.add_argument("--percentile", type=float, default=90.0)
    args = p.parse_args()

    pred = load_csv(args.pred)
    true = load_csv(args.true)
    mask = load_csv(args.mask)

    pred_flat = pred.flatten()
    true_flat = true.flatten()

    mae = float(np.mean(np.abs(pred_flat-true_flat)))
    rmse = float(sqrt(np.mean((pred_flat-true_flat)**2)))

    pred_min, pred_max, pred_mean = float(pred_flat.min()), float(pred_flat.max()), float(pred_flat.mean())
    true_min, true_max, true_mean = float(true_flat.min()), float(true_flat.max()), float(true_flat.mean())

    pred_thresh = float(np.percentile(pred_flat, args.percentile))
    true_thresh = float(np.percentile(true_flat, args.percentile))

    pred_mask = (pred >= pred_thresh).astype(int)
    true_mask = (true >= true_thresh).astype(int)

    mask_unique = np.unique(mask.flatten())
    mask_sum = int(np.sum(mask))
    pred_mask_sum = int(np.sum(pred_mask))
    true_mask_sum = int(np.sum(true_mask))

    f1_pred_vs_true = binary_f1(true_mask, pred_mask)
    f1_file_vs_pred = binary_f1(pred_mask, mask)

    print(f"PRED summary: min={pred_min:.6e}, max={pred_max:.6e}, mean={pred_mean:.6e}")
    print(f"TRUE summary: min={true_min:.6e}, max={true_max:.6e}, mean={true_mean:.6e}")
    print(f"MAE={mae:.6e}, RMSE={rmse:.6e}")
    print(f"{args.percentile}th percentile -> pred_thresh={pred_thresh:.6e}, true_thresh={true_thresh:.6e}")
    print(f"pred_mask_sum={pred_mask_sum}, true_mask_sum={true_mask_sum}, mask_file_sum={mask_sum}")
    print(f"mask_file unique values: {mask_unique}")
    print(f"F1(pred_mask vs true_mask) = {f1_pred_vs_true:.4f}")
    print(f"F1(mask_file vs pred_mask) = {f1_file_vs_pred:.4f}")

if __name__ == "__main__":
    main()
