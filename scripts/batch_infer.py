import argparse
import os
import numpy as np
import torch
from src.model import SmallUNet
from src.data_pipeline import load_map_csv
from sklearn.metrics import mean_absolute_error, f1_score


def denormalize(x, mean, std):
    return x * (std + 1e-8) + mean


def run_ts(model_path, inp_n):
    m = torch.jit.load(model_path)
    m.eval()
    x = torch.from_numpy(inp_n[np.newaxis, np.newaxis, ...]).float()
    with torch.no_grad():
        y = m(x).cpu().numpy()[0,0]
    return y


def run_checkpoint(ckpt_path, inp_n, base=32, device='cpu'):
    ckpt = torch.load(ckpt_path, map_location=device)
    m = SmallUNet(in_ch=1, out_ch=1, base=base).to(device)
    m.load_state_dict(ckpt['model_state'])
    m.eval()
    x = torch.from_numpy(inp_n[np.newaxis, np.newaxis, ...]).float().to(device)
    with torch.no_grad():
        y = m(x).cpu().numpy()[0,0]
    return y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', required=True, help='directory with *_current.csv and *_ir_drop.csv')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--ts-model', help='TorchScript model path')
    group.add_argument('--checkpoint', help='PyTorch checkpoint path')
    parser.add_argument('--base', type=int, default=32, help='base channels if using checkpoint')
    parser.add_argument('--stats', default=None, help='npz file with inp_mean/inp_std/tgt_mean/tgt_std')
    parser.add_argument('--out-dir', default='outputs/batch_infer')
    parser.add_argument('--percentile', type=float, default=90.0, help='percentile for hotspot mask')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = os.listdir(args.input_dir)
    inp_suffix = '_current.csv'
    tgt_suffix = '_ir_drop.csv'

    stats = None
    if args.stats is not None:
        stats = np.load(args.stats)

    results = []
    all_true_masks = []
    all_pred_masks = []

    for f in sorted(files):
        if not f.endswith(inp_suffix):
            continue
        base = f[:-len(inp_suffix)]
        in_path = os.path.join(args.input_dir, f)
        tgt_path = os.path.join(args.input_dir, base + tgt_suffix)
        inp = load_map_csv(in_path)
        has_tgt = os.path.exists(tgt_path)
        if has_tgt:
            tgt = load_map_csv(tgt_path)

        # normalize
        if stats is not None:
            inp_n = (inp - float(stats['inp_mean'])) / (float(stats['inp_std']) + 1e-8)
        else:
            inp_n = (inp - inp.mean()) / (inp.std() + 1e-8)

        # run model
        if args.ts_model:
            pred_n = run_ts(args.ts_model, inp_n)
        else:
            pred_n = run_checkpoint(args.checkpoint, inp_n, base=args.base)

        if stats is not None:
            pred = denormalize(pred_n, float(stats['tgt_mean']), float(stats['tgt_std']))
        else:
            pred = pred_n

        # save prediction
        out_pred = os.path.join(args.out_dir, base + '_pred.csv')
        np.savetxt(out_pred, pred, delimiter=',')

        # hotspot mask
        if has_tgt:
            thr = np.percentile(tgt, args.percentile)
            true_mask = (tgt > thr).astype(int)
            pred_mask = (pred > thr).astype(int)
            mae = mean_absolute_error(tgt.ravel(), pred.ravel())
            f1 = f1_score(true_mask.ravel(), pred_mask.ravel(), zero_division=0)
            results.append({'map': base, 'mae': float(mae), 'f1': float(f1)})
            all_true_masks.append(true_mask.ravel())
            all_pred_masks.append(pred_mask.ravel())
        else:
            thr = np.percentile(pred, args.percentile)
            pred_mask = (pred > thr).astype(int)
            np.savetxt(os.path.join(args.out_dir, base + '_pred_mask.csv'), pred_mask, delimiter=',', fmt='%d')
            results.append({'map': base, 'mae': None, 'f1': None})

    # aggregate metrics
    if len(all_true_masks) > 0:
        y_true = np.concatenate(all_true_masks)
        y_pred = np.concatenate(all_pred_masks)
        overall_f1 = f1_score(y_true, y_pred, zero_division=0)
        overall_mae = float(np.mean([r['mae'] for r in results if r['mae'] is not None]))
    else:
        overall_f1 = None
        overall_mae = None

    # write summary
    import json
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump({'maps': results, 'overall_mae': overall_mae, 'overall_f1': overall_f1}, f, indent=2)

    print('Wrote outputs to', args.out_dir)
    print('Overall MAE:', overall_mae, 'Overall F1:', overall_f1)


if __name__ == '__main__':
    main()
