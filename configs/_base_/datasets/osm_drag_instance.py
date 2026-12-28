dataset_type = 'OSM_Dataset'
data_root = 'data/bonai/'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations',
         with_bbox=True,
         with_mask=True,
         with_offset=True,
         with_building_mask=True,
         with_footprint_mask=True,
         with_roof_mask=False,
         with_osm=True),
    # dict(type='Footprint2OSM', ),
    dict(type='RandomFlip', flip_ratio=0.5, direction=['horizontal', 'vertical']),
    dict(type='Resize', img_scale=(1024,1024), keep_ratio=True),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_masks', 'gt_offsets',
                               'gt_building_masks', 'gt_osm_bboxes', 'gt_osm_masks', 'gt_osm_offsets', 'gt_footprint_masks']),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations',
         with_bbox=True,
         with_mask=True,
         with_offset=False,
         with_building_mask=False),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1024, 1024),
        flip=True,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            # dict(type='RandomFlip', flip_ratio=0.5),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img','gt_masks']),
            # dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_bboxes','gt_masks'
                                       ]),
        ])
]
cities = ['shanghai', 'beijing', 'jinan', 'haerbin', 'chengdu']
# cities = ['shanghai', 'beijing', 'haerbin', 'chengdu']

train_ann_file = []
img_prefix = []

val_ann_file = []
val_image_prefix = []
for city in cities:
    train_ann_file.append(data_root + 'coco_building_seg/building_seg_bonai_{}_trainval.json'.format(city))
    img_prefix.append("data/bonai/trainval/images")

val_ann_file.append(data_root + 'coco_building_seg/building_seg_bonai_jinan_trainval.json')
val_image_prefix.append("data/bonai/trainval/images")
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=1,
    train=dict(
        type=dataset_type,
        ann_file=train_ann_file,
        img_prefix=img_prefix,
        bbox_type='roof',
        mask_type='roof',
        pipeline=train_pipeline),
    val=dict(
        type=dataset_type,
        ann_file=val_ann_file[0],
        img_prefix=val_image_prefix[0],
        gt_footprint_csv_file="",
        bbox_type='roof',
        mask_type='roof',
        pipeline=test_pipeline),

    test=dict(
        type='BONAI',
        ann_file = 'data/bonai/coco/bonai_shanghai_xian_test.json',
        img_prefix='data/bonai/test/test',
        gt_footprint_csv_file="",
        bbox_type='osm',
        mask_type='osm',
        pipeline=test_pipeline),
    )

evaluation = dict(interval=1, metric=['bbox', 'segm'])
