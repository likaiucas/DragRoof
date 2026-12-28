# DragRoof

**ObliCity: A Benchmark and Baseline for Roof-to-Ground Projection Displacement Correction**

[ObliCity dataset on ScienceDB](https://www.scidb.cn/s/JjIvyu) · [50-image re-annotation experiment](experiments/reannotation/README.md) · [简体中文](README.zh-CN.md)

The original ObliCity dataset is available at <https://www.scidb.cn/s/JjIvyu>. The original research implementation uses the [MMDetection fork](mmdet) in this checkout. The [standalone PyTorch implementation](dragroof) uses a separate environment.

## Original MMDetection implementation

Start with [the training and inference guide](MMDETECTION.md). The research code retains the internal names FM4Foot and FMFoot.

| Component | Source |
| --- | --- |
| Detector and iterative inference | [FM4Foot.py](mmdet/models/detectors/FM4Foot.py) |
| Mask, displacement and continuation heads | [fm_decoder.py](mmdet/models/roi_heads/fm_decoder.py) |
| Data loading and transforms | [datasets](mmdet/datasets) |
| MMCV extensions | [mmcv_custom](mmcv_custom) |
| BONAI and ObliCity configurations | [configs/FM4Foot](configs/FM4Foot) |
| Training and prediction | [train.py](tools/train.py), [dist_train.sh](tools/dist_train.sh), [test_offset.py](tools/test_offset.py) |

## Standalone PyTorch implementation

This PyTorch implementation takes an RGB image and roof polygons. For each annotation it estimates one displacement vector and translates every vertex by the same amount. It preserves annotation IDs even when two prompts have the same bounding box. No MMDetection, MMCV or custom CUDA extensions are required.

### Quick start

Use Python 3.10+ with an appropriate PyTorch build for your machine. From the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m dragroof --help
```

**With weights.** Place the exported state dictionary at `checkpoints/dragroof_vit_b.pth`. The ViT-B checkpoint is not bundled in this repository. If you do not have it, use the pipeline check below. Check its hash, then run the synthetic example:

```bash
python tools/check_weights.py
python -m dragroof predict --images demo --annotations demo/example.json --weights checkpoints/dragroof_vit_b.pth --output runs/pred.json --visualize runs/overlays
python -m dragroof evaluate --annotations demo/example.json --predictions runs/pred.json
```

Gold indicates the roof, turquoise the estimated footprint. The synthetic image checks the interface only. Use `--device cpu` to force CPU execution, or lower `--chunk` to reduce peak decoder memory.

**Without weights.** This runs a small randomly initialized model for a pipeline check:

```bash
python -m dragroof train --tiny --images demo --annotations demo/example.json --epochs 1 --output runs/tiny
python -m dragroof predict --images demo --annotations demo/example.json --weights runs/tiny/last.pth --output runs/tiny/pred.json
```

### Data and coordinates

The JSON input follows the ObliCity structure. Image filenames are relative to the image directory. Every annotation needs a unique ID, image ID and roof. Use flat alternating x,y pixel coordinates or a list of exterior rings. Holes and RLE are unsupported.

```json
{
  "images": [{"id": 1, "file_name": "example.png"}],
  "annotations": [{"id": 7, "image_id": 1, "roof_mask": [50,35,204,35,204,127,50,127], "offset": [-12,-32]}]
}
```

- Coordinates increase to the right and down. The stored RFOV equals **roof minus footprint**. Subtract the offset from a roof vertex to obtain the corresponding footprint vertex. In the example the vertex (50, 35) becomes (62, 67).
- Inference reads only the image, IDs and roofs. Training and evaluation require `offset` in original-image pixels. Training accepts `footprint_mask` and `building_mask`. If absent it derives the footprint by translation and approximates the building mask by the union of the roof and footprint.
- The JSON output stores `id`, `image_id`, `offset`, `steps` and translated `footprint_mask` rings. The evaluator joins on IDs, rejects duplicate or mismatched predictions, reports missing IDs and computes errors on matched records.
- EPE and LE use pixels. AE uses radians and is zero if either vector has zero length. Group means use the open intervals (0,10), ..., (90,100), (100,infinity). Boundary cases stay in the overall means. An unweighted mean across all eleven groups is null when any group is empty.

### Training and conversion

```bash
python -m dragroof train --images data/images --annotations data/train.json --weights checkpoints/dragroof_vit_b.pth --freeze-encoder --epochs 10 --max-prompts 8 --output runs/finetune
python -m dragroof convert input.pth checkpoints/converted.pth
```

Training uses one image per step, SGD, linear warmup, random flips and one shared interpolation fraction per image. Omit `--freeze-encoder` to train the backbone. Omitting `--weights` initializes randomly. The default schedule runs 48 epochs with decays at 32 and 44. The saved `last.pth` contains model parameters and epoch metadata. Loading it starts a new optimizer. Use a separate output directory for each run.

Conversion accepts a tensor dictionary or a weights-only-loadable checkpoint containing `state_dict`. It removes a leading `module.` and legacy pixel buffers, checks all parameter shapes strictly and saves a new file. For a trusted legacy training archive containing other Python objects, first export its tensor state dictionary in the original environment.

### Compatibility and scope

The encoder and decoder preserve the ViT-B checkpoint layout, including the order of the global, residual and continuation heads. The old flag estimates continuation. We use one minus its sigmoid probability as the stop score. By default a score above 0.5 stops the trajectory, with five predictions at most.

The default update translates the initial mask by the accumulated residual. The optional `--legacy-shift` reapplies that cumulative shift to the previous mask as in the archived detector. The first stopping prediction uses its global estimate directly. A later stop combines the global estimates with the displacement accumulated **before** the stopping step. Without a stop the prediction averages the global estimates only.

[Validation and limitations](VALIDATION.md) describes what has been checked. This is a standalone implementation. Its preprocessing, ID association and training loop can differ from historical evaluation scripts.

## Attribution

See [NOTICE.md](NOTICE.md) for component provenance. The demo uses a synthetic example generated with `python demo/make_example.py`. The 50 study images and anonymized labels are under [experiments/reannotation](experiments/reannotation). The full dataset remains on ScienceDB.
