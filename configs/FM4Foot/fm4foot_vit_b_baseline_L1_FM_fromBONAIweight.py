_base_ = [
    '../_base_/models/dragosm.py',
    '../_base_/datasets/osm_drag_instance.py',
    '../_base_/schedules/schedule_4x.py',
    '../_base_/default_runtime.py'
]

# Optional initialization checkpoint can be supplied with --options load_from=...
load_from = None
train_cfg = dict(
        max_num = 60,
)
train_stage = 2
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
        with_flow_match = True,
         with_roof_mask=True,
         with_end_flag = True,
         ),
    dict(type='RandomFlip', flip_ratio=0.5, direction=['horizontal', 'vertical']),
    dict(type='Resize', img_scale=(1024,1024), keep_ratio=True),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_masks', 'gt_offsets', 'gt_fm_offsets',
                               'gt_building_masks', 'gt_fm_masks',  'gt_footprint_masks', 'gt_roof_masks',
                               'gt_end_flags'
                               ]),
]
model = dict(
    type='FM4Foot',
    train_cfg = train_cfg,
    self_regression = 4,
    mask_decoder = dict(
        type='FM_Decoder',
        with_end_token=True,
        offset_coder=dict(
            type='DeltaXYOffsetCoder_Transformer',
            image_size = (300,300),
            target_means=[0.0, 0.0],
            target_stds=[0.5, 0.5]),
        osm2foot_coder=dict(
            type='DeltaXYOffsetCoder_Transformer',
            image_size = (300,300),
            target_means=[0.0, 0.0],
            target_stds=[0.5, 0.5]),
        offset_aug=None,
    )
)



train_ann_file = [
    'data/oblicity/ann_jsons/building_seg_bonai_beijing_trainval_v2.json',
    'data/oblicity/ann_jsons/building_seg_bonai_chengdu_trainval_v2.json',
                  'data/oblicity/ann_jsons/building_seg_bonai_haerbin_trainval_v2.json',
                  'data/oblicity/ann_jsons/building_seg_bonai_shanghai_trainval_v2.json',
                  'data/oblicity/ann_jsons/train_annot_v4_v2.json',
                  'data/oblicity/ann_jsons/aero_train_v2.json'

                  ]

img_prefix = [
    'data/bonai/trainval/images','data/bonai/trainval/images',
              'data/bonai/trainval/images','data/bonai/trainval/images',
              'data/oblicity/irsa_images',
              'data/oblicity/aero_images'
              ]

data = dict(
    train=dict(
        ann_file=train_ann_file,
        img_prefix=img_prefix,
        pipeline = train_pipeline,),
    test=dict(
        ann_file='data/oblicity/ann_jsons/test_annot_v5_v2.json',
        img_prefix='data/oblicity/test_images',
        )
)
find_unused_parameters = True
