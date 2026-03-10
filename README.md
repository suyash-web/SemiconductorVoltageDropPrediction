# Submission README — ML for Static IR-drop (Problem D)

Contents
- `best_checkpoint.pth` (trained model checkpoint)
- `model_ts_opt.pt` (optimized TorchScript for CPU inference)
- `outputs/stats.npz` (global normalization stats)
- `scripts/` (inference and evaluation scripts)

Summary

Model: SmallUNet (U-Net style conv encoder-decoder) implemented in `src/model.py`.
Trained with `--base 16` (smaller channel width) on the provided benchmark maps.

Preprocessing
- Input: CSV maps (current density) loaded via `src/data_pipeline.py`.
- Global stats: `outputs/stats.npz` used for normalization/denormalization.

Performance (key numbers)
- Validation MAE (mean over maps): 0.0002791748942399863
- Best hotspot percentile: 90.0 with F1 = 0.3335 (overall)
- Example map (current_map00): MAE = 1.892104e-04, hotspot F1 (pred vs true) = 0.4325
- CPU latency (821x821) optimized TorchScript: ~211.8 ms per map (avg over 200 runs)

Runtime / Reproducibility
1. Create environment and install deps:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
2. Compute global stats (if not included):
```bash
PYTHONPATH=. python3 scripts/compute_stats.py --data-dir benchmarks/fake-circuit-data --out outputs/stats.npz
```
3. Single-map inference (denormalized outputs + percentile mask):
```bash
PYTHONPATH=. python3 scripts/infer.py --checkpoint best_checkpoint.pth \
  --input-csv benchmarks/fake-circuit-data/current_map00_current.csv \
  --output-dir outputs/infer --hotspot-percentile 90 --base 16 --stats outputs/stats.npz
```
4. Evaluate on validation set (MAE, percentile F1):
```bash
PYTHONPATH=. python3 scripts/evaluate.py --data-dir benchmarks/fake-circuit-data --checkpoint best_checkpoint.pth --stats outputs/stats.npz --base 16
```

Notes, Assumptions & Limitations
- Trained using only layout-derived CSV feature maps provided in the dataset (current, PDN density, etc. where available).
- Hotspot detection uses percentile-based thresholding by default (90th percentile recommended per validation).
- Runtime target in problem brief ("few milliseconds") is ambitious for CPU; reported numbers are for CPU inference. GPU or runtime-specific accelerators (TensorRT/OpenVINO) recommended for real-time.

Potential Improvements
- Quantize model for CPU inference (dynamic/static quantization).
- Export ONNX and run with TensorRT or OpenVINO for lower latency.
- Model-level improvements: distillation, pruning, or further architecture tuning to improve F1/MAE.

Included Files
- `best_checkpoint.pth` (link or copy into this folder before submission)
- `model_ts_opt.pt` (optimized TorchScript)
- `outputs/stats.npz`
- `scripts/infer.py`, `scripts/evaluate.py`, `scripts/inspect_preds.py`, `scripts/batch_infer.py`
- `outputs_small/report/metrics.txt`, `outputs_small/report/inspect_map00.txt` (performance summaries)

Contact
For questions about reproducing the experiments or clarifications: swaphubworkforce@asu.edu
