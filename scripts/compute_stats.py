import argparse
import os
import numpy as np
from src.data_pipeline import load_map_csv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="outputs/stats.npz")
    args = parser.parse_args()

    files = os.listdir(args.data_dir)
    inp_suffix = "_current.csv"
    tgt_suffix = "_ir_drop.csv"
    inps = []
    tgts = []
    for f in files:
        if f.endswith(inp_suffix):
            base = f[:-len(inp_suffix)]
            tgt_name = base + tgt_suffix
            if tgt_name in files:
                inp = load_map_csv(os.path.join(args.data_dir, f))
                tgt = load_map_csv(os.path.join(args.data_dir, tgt_name))
                inps.append(inp)
                tgts.append(tgt)
    if len(inps) == 0:
        raise RuntimeError("No matching input/target pairs found")
    all_inp = np.concatenate([x.ravel() for x in inps])
    all_tgt = np.concatenate([x.ravel() for x in tgts])
    stats = {
        "inp_mean": float(all_inp.mean()),
        "inp_std": float(all_inp.std()),
        "tgt_mean": float(all_tgt.mean()),
        "tgt_std": float(all_tgt.std())
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, **stats)
    print("Saved stats to", args.out)

if __name__ == "__main__":
    main()
