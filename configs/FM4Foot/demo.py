_base_ = ['./fm4foot_vit_b_baseline_L1_FM_fromBONAIweight.py']
data = dict(workers_per_gpu=0, train=dict(ann_file='demo/train.json', img_prefix='demo'))
total_epochs = 1
log_config = dict(interval=1)
