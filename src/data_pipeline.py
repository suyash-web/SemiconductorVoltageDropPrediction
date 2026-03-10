import os
import numpy as np
from torch.utils.data import Dataset
import torch

def load_map_csv(path):
    try:
        arr = np.loadtxt(path, delimiter=',')
    except Exception as e:
        raise FileNotFoundError(f"Could not load CSV '{path}': {e}")
    return arr.astype(np.float32)

class IRMapDataset(Dataset):
    """Simple dataset that loads current -> ir_drop map pairs from CSVs.
    Expects filenames like current_mapXX_current.csv and current_mapXX_ir_drop.csv
    in a single directory.
    """
    def __init__(self, directory, input_key="current", target_key="ir_drop", transform=None, stats_path=None):
        self.directory = directory
        self.transform = transform
        if not os.path.isdir(directory):
            raise ValueError(f"Data directory not found: {directory}")
        files = os.listdir(directory)
        # find unique prefixes by matching files that end with _<input_key>.csv
        prefixes = set()
        input_suffix = f"_{input_key}.csv"
        target_suffix = f"_{target_key}.csv"
        for f in files:
            if f.endswith(input_suffix):
                base = f[:-len(input_suffix)]
                # ensure the matching target file exists
                if base + target_suffix in files:
                    prefixes.add(base)
                else:
                    print(f"Warning: found input {f} but missing target {base+target_suffix}")
        self.prefixes = sorted(list(prefixes))
        self.input_key = input_key
        self.target_key = target_key
        # optional global stats npz with keys: inp_mean, inp_std, tgt_mean, tgt_std
        self.stats = None
        if stats_path is not None:
            if os.path.exists(stats_path):
                data = np.load(stats_path)
                self.stats = {
                    'inp_mean': float(data['inp_mean']),
                    'inp_std': float(data['inp_std']),
                    'tgt_mean': float(data['tgt_mean']),
                    'tgt_std': float(data['tgt_std'])
                }
            else:
                raise ValueError(f"stats_path not found: {stats_path}")

    def __len__(self):
        return len(self.prefixes)

    def __getitem__(self, idx):
        pref = self.prefixes[idx]
        in_path = os.path.join(self.directory, pref + "_" + self.input_key + ".csv")
        tgt_path = os.path.join(self.directory, pref + "_" + self.target_key + ".csv")
        inp = load_map_csv(in_path)
        tgt = load_map_csv(tgt_path)
        # normalize: use global stats if provided, otherwise per-sample
        if self.stats is not None:
            inp = (inp - self.stats['inp_mean']) / (self.stats['inp_std'] + 1e-8)
            tgt = (tgt - self.stats['tgt_mean']) / (self.stats['tgt_std'] + 1e-8)
        else:
            inp_mean = inp.mean()
            inp_std = inp.std() + 1e-8
            inp = (inp - inp_mean) / inp_std
            tgt_mean = tgt.mean()
            tgt_std = tgt.std() + 1e-8
            tgt = (tgt - tgt_mean) / tgt_std
        # make channel-first torch tensors
        inp_t = torch.from_numpy(inp[np.newaxis,...])
        tgt_t = torch.from_numpy(tgt[np.newaxis,...])
        sample = {"input": inp_t, "target": tgt_t, "meta": {"prefix": pref}}
        if self.transform:
            sample = self.transform(sample)
        return sample
