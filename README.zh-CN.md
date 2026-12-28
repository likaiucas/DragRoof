# DragRoof 中文说明

[ObliCity 数据集](https://www.scidb.cn/s/JjIvyu) · [50 张影像复标实验](experiments/reannotation/README.md) · [English](README.md)

## 原版 MMDetection 工程

论文所用的定制框架在 [mmdet](mmdet) 和 [mmcv_custom](mmcv_custom) 中。源码沿用开发时的内部名称 FM4Foot。可以直接查看[检测器](mmdet/models/detectors/FM4Foot.py)、[解码器](mmdet/models/roi_heads/fm_decoder.py)和[训练配置](configs/FM4Foot)。

请在独立环境中使用仓库内的框架。原环境使用 Python 3.8、PyTorch 1.7.0、torchvision 0.8.0、CUDA 11.0 和 mmcv-full 1.7.0。请先阅读[环境、数据目录及多卡训练说明](MMDETECTION.md)。以下命令从仓库根目录执行。

~~~bash
# 单卡合成样例训练
python tools/train.py --config configs/FM4Foot/demo.py --work-dir work_dirs/demo

# 使用 BONAI 初始化权重训练 ObliCity
CFG=configs/FM4Foot/fm4foot_vit_b_baseline_L1_FM_fromBONAIweight.py
python tools/train.py --config "$CFG" --work-dir work_dirs/oblicity --options load_from=work_dirs/bonai/latest.pth

# 用本地可信权重运行原版推理
python tools/test_offset.py "$CFG" work_dirs/oblicity/epoch_48.pth --images demo --annotations demo/example.json --device cpu --out runs/mm-pred.json
~~~

仓库未附模型权重。正式训练前请按本地数据位置逐项对应修改 train_ann_file 与 img_prefix。训练标注格式见 [demo/train.json](demo/train.json)。推理只需要正方形影像和屋顶多边形提示，格式见 [demo/example.json](demo/example.json)。预测的 offset 为屋顶坐标减去底面坐标，单位为原图像素。

## 独立 PyTorch 版

在另一个 Python 3.10 及以上环境中安装。以下命令可在没有预训练权重时检查流程。

~~~bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m dragroof train --tiny --images demo --annotations demo/example.json --epochs 1 --output runs/tiny
python -m dragroof predict --images demo --annotations demo/example.json --weights runs/tiny/last.pth --output runs/tiny/pred.json
python -m dragroof evaluate --annotations demo/example.json --predictions runs/tiny/pred.json
~~~

评估原版推理结果时，将最后一条命令的预测文件改为 runs/mm-pred.json。独立版的默认掩膜平移方式与原版有差别，可使用 --legacy-shift 复现原版的累计平移方式。详见[验证记录](VALIDATION.md)。
