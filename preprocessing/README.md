# Chapter 2 — Preprocessing

Raw microscopy tracks, cell masks and trajectory features → DeepSPT fingerprints.

| Script | Purpose |
|---|---|
| `segmentation_pipeline.py` | Adaptive Cellpose grid search over diameter, flow threshold and cell-probability threshold on fluorescence reference images. |
| `manual_segmentation_tester.py` | Interactive helper for trying one Cellpose configuration and saving overlays / IoU summaries. |
| `segmentation/segmentation_thesis_figure.py` | Recreates the supplementary Cellpose benchmark figure with the final manual benchmark settings. |
| `deepspt_feature_extraction.py` | DeepSPT temporal segmentation + 40-feature fingerprint extraction per track.  From `paper/process_deepspt_features.py`. |

## Segmentation provenance

The thesis analyses use manually drawn cell masks for track-to-cell assignment. Cellpose is documented here as a future automation benchmark only; the reported UMAP, clustering, classification and DeepSPT results do not use Cellpose-generated masks.

The supplementary Cellpose benchmark uses:

| Setting | Value |
|---|---|
| Model | `cpsam` / Cellpose-SAM |
| Patients | `Patient 5A`, `Patient 7A` |
| Random seed | `42` |
| Diameter | `175` pixels |
| Flow threshold | `-0.4` |
| Cell-probability threshold | `-5` |
| Normalisation | enabled, percentile `(10, 75)` |
| Inference extras | `channels=[0, 0]`, `max_size_fraction=1.0`, `tile_overlap=0.2`, `augment=True` |

The adaptive grid search starts with diameter `50-300` in steps of `30`, flow threshold `0.1-0.8` in steps of `0.15` and cell-probability threshold `-2` to `2` in steps of `1`, followed by refinement around the current best configuration.

See `AUDIT.md` for diff status vs the paper copy.  Run from thesis root:

```bash
python run_all.py --chapter preprocessing
```
