# Original DragRoof implementation

Run commands from the repository root on Linux. Use this checkout's modified MMDetection 2.3.0 and MMCV extensions. Installing a stock mmdet package can shadow the custom registry. The root pyproject.toml installs only the independent PyTorch version.

## Environment

The research environment used Python 3.8.16, PyTorch 1.7.0, torchvision 0.8.0, CUDA 11.0 and mmcv-full 1.7.0. Install matching PyTorch and torchvision builds first, then mmcv-full with compiled operators for that PyTorch/CUDA combination. Use a separate environment for the standalone CLI.

Additional packages in the tested environment included NumPy 1.23.5, OpenCV 4.7.0.72, Pillow 9.4.0, matplotlib 3.7.1, scipy 1.9.1, terminaltables 3.1.10, einops 0.8.0, timm 1.0.11, yapf 0.33.0, six and the pycocotools API. These are recorded versions from an existing environment. Check that dependency resolution preserves your PyTorch build.

~~~bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -c "import mmdet, mmcv, mmcv.ops; print(mmdet.__file__, mmcv.__version__)"
python tools/train.py --help
python tools/check_prompt_coverage.py
# One synthetic training batch on a CUDA GPU
python tools/train.py --config configs/FM4Foot/demo.py --work-dir work_dirs/demo
~~~

## Training

The [BONAI configuration](configs/FM4Foot/fm4foot_vit_b_baseline_L2_wend.py) reads city annotations in data/bonai/coco_building_seg and images in data/bonai/trainval/images. For [ObliCity](https://www.scidb.cn/s/JjIvyu), edit train_ann_file and img_prefix in the [main configuration](configs/FM4Foot/fm4foot_vit_b_baseline_L1_FM_fromBONAIweight.py) together. Each JSON file has one corresponding image directory. The default order is four BONAI cities, IRSA and Aero. Place the six processed JSON files under data/oblicity/ann_jsons and the images in data/bonai/trainval/images, data/oblicity/irsa_images and data/oblicity/aero_images, or adjust the paths to your local export.

The training loader uses COCO images, categories and annotations. See [a synthetic training record](demo/train.json) for the roof segmentation, bbox, footprint_mask, building_seg and offset fields. The 50-image re-annotation study is for validation only.

~~~bash
BASE=configs/FM4Foot/fm4foot_vit_b_baseline_L2_wend.py
CFG=configs/FM4Foot/fm4foot_vit_b_baseline_L1_FM_fromBONAIweight.py
python tools/train.py --config "$BASE" --work-dir work_dirs/bonai
python tools/train.py --config "$CFG" --work-dir work_dirs/oblicity --options load_from=work_dirs/bonai/latest.pth
# Alternative distributed launch on four GPUs
bash tools/dist_train.sh "$CFG" 4 --work-dir work_dirs/oblicity_dist --options load_from=work_dirs/bonai/latest.pth
~~~

The portable configs set load_from to None. Supply the desired initialization explicitly. Training requires CUDA. The default schedule runs for 48 epochs. Checkpoints are not included.

## Offset inference

In test mode the BONAI loader keeps boxes that lie entirely outside the image.
The original annotation IDs are available in the image metadata as prompt_ids.
Training still skips boxes with no image intersection. The CLI below preserves
the input IDs directly and checks the number of predictions at every step.

An off-image polygon can rasterize to an empty mask. In mask mode, two such
prompts on the same image provide identical inputs and can yield identical
offsets. Count these records separately when interpreting results. The legacy
MMDetection test config reads osm_mask, while the CLI below reads roof_mask.
Changing coverage or prompt fields requires a fresh evaluation.

Use a trusted local FM4Foot checkpoint. PyTorch 1.7 uses pickle for loading. The new command wraps the original detector's forward_test and retains its cumulative mask updates. It accepts square RGB images and polygon roof_mask prompts as in [example.json](demo/example.json). Ground-truth offsets are unnecessary. The output contains one id, image_id, offset and step count per prompt. Offsets are roof minus footprint in original image pixels.

~~~bash
CFG=configs/FM4Foot/fm4foot_vit_b_baseline_L1_FM_fromBONAIweight.py
python tools/test_offset.py "$CFG" work_dirs/oblicity/epoch_48.pth --images demo --annotations demo/example.json --device cpu --out runs/mm-pred.json
~~~

Use --device cuda for GPU inference. Lower --chunk to reduce peak memory on dense scenes. Each chunk re-encodes the image. To compute offset metrics, switch to the [standalone environment](README.md#standalone-pytorch-implementation) and run the following with unique annotation IDs.

~~~bash
python -m dragroof evaluate --annotations demo/example.json --predictions runs/mm-pred.json
~~~
