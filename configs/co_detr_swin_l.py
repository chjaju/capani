# Co-DETR + Swin-L 학습 설정 (MMDetection 3.x)
# COCO bbox AP SOTA 모델
# Cascade RCNN과 앙상블 시 F1 84% 이상 목표
#
# 설치:
#   cd /path/to/mmdetection
#   pip install -v -e ".[optional]"
#   # projects/CO-DETR 자동 포함됨

DATA_ROOT   = "/Users/jujangchoi/capani/data/coco/"
NUM_CLASSES = 6

# ── 모델 ──────────────────────────────────────────────────────
model = dict(
    type="CoDETR",
    use_lsj=False,
    # Co-DETR: Collaborative Training with auxiliary heads
    # DETR 헤드 + 보조 ATSS/Faster RCNN 헤드가 서로 학습 강화
    eval_module="detr",   # 추론 시 DETR 헤드 사용
    data_preprocessor=dict(
        type="DetDataPreprocessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=1,
    ),
    backbone=dict(
        type="SwinTransformer",
        embed_dims=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        window_size=12,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.4,
        patch_norm=True,
        out_indices=(0, 1, 2, 3),
        with_cp=True,   # 메모리 절약을 위한 checkpoint
        pretrained="https://download.openmmlab.com/mmdetection/v2.0/"
                   "swin/mask_rcnn_swin-l-p4-w12_fpn_ms-3x_coco/"
                   "mask_rcnn_swin-l-p4-w12_fpn_ms-3x_coco_20220407_"
                   "104949-4af50f25.pth",
    ),
    neck=dict(
        type="ChannelMapper",
        in_channels=[192, 384, 768, 1536],
        kernel_size=1,
        out_channels=256,
        act_cfg=None,
        norm_cfg=dict(type="GN", num_groups=32),
        num_outs=5,
    ),
    query_head=dict(
        type="CoDINOHead",
        num_query=900,
        num_classes=NUM_CLASSES,
        in_channels=2048,
        as_two_stage=True,
        dn_cfg=dict(
            label_noise_scale=0.5,
            box_noise_scale=1.0,
            group_cfg=dict(dynamic=True, num_groups=None, num_dn_queries=100),
        ),
        transformer=dict(
            type="CoDinoTransformer",
            with_coord_feat=False,
            num_co_heads=2,     # 보조 헤드 수
            num_feature_levels=5,
            encoder=dict(
                num_layers=6,
                with_cp=4,
                layer_cfg=dict(
                    self_attn_cfg=dict(
                        embed_dims=256, num_levels=5, dropout=0.0
                    ),
                    ffn_cfg=dict(
                        embed_dims=256, feedforward_channels=2048, ffn_drop=0.0
                    ),
                ),
            ),
            decoder=dict(
                num_layers=6,
                return_intermediate=True,
                layer_cfg=dict(
                    self_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
                    cross_attn_cfg=dict(embed_dims=256, num_levels=5, dropout=0.0),
                    ffn_cfg=dict(
                        embed_dims=256, feedforward_channels=2048, ffn_drop=0.0
                    ),
                ),
                post_norm_cfg=None,
            ),
        ),
        positional_encoding=dict(
            num_feats=128, normalize=True, offset=0.0, temperature=20
        ),
        loss_cls=dict(
            type="QualityFocalLoss",
            use_sigmoid=True,
            beta=2.0,
            loss_weight=1.0,
        ),
        loss_bbox=dict(type="L1Loss", loss_weight=5.0),
        loss_iou=dict(type="GIoULoss", loss_weight=2.0),
    ),
    aux_head=[
        # 보조 헤드 1: ATSS
        dict(
            type="CoATSSHead",
            num_classes=NUM_CLASSES,
            in_channels=256,
            stacked_convs=1,
            feat_channels=256,
            anchor_generator=dict(
                type="AnchorGenerator",
                ratios=[1.0],
                octave_base_scale=8,
                scales_per_octave=1,
                center_offset=0.0,
                strides=[4, 8, 16, 32, 64],
            ),
            bbox_coder=dict(
                type="DeltaXYWHBBoxCoder",
                target_means=[0.0, 0.0, 0.0, 0.0],
                target_stds=[0.1, 0.1, 0.2, 0.2],
            ),
            loss_cls=dict(
                type="FocalLoss", use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=1.0
            ),
            loss_bbox=dict(type="GIoULoss", loss_weight=2.0),
            loss_centerness=dict(type="CrossEntropyLoss", use_sigmoid=True, loss_weight=1.0),
            train_cfg=dict(
                assigner=dict(type="ATSSAssigner", topk=9),
                allowed_border=-1,
                pos_weight=-1,
                debug=False,
            ),
            test_cfg=dict(
                nms_pre=1000,
                min_bbox_size=0,
                score_thr=0.05,
                nms=dict(type="nms", iou_threshold=0.6),
                max_per_img=100,
            ),
        ),
        # 보조 헤드 2: Faster RCNN style
        dict(
            type="CoRoIHead",
            num_classes=NUM_CLASSES,
            bbox_roi_extractor=dict(
                type="SingleRoIExtractor",
                roi_layer=dict(type="RoIAlign", output_size=7, sampling_ratio=0),
                out_channels=256,
                featmap_strides=[4, 8, 16, 32],
            ),
            bbox_head=dict(
                type="Shared2FCBBoxHead",
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=NUM_CLASSES,
                bbox_coder=dict(
                    type="DeltaXYWHBBoxCoder",
                    target_means=[0.0, 0.0, 0.0, 0.0],
                    target_stds=[0.1, 0.1, 0.2, 0.2],
                ),
                reg_class_agnostic=False,
                loss_cls=dict(
                    type="CrossEntropyLoss", use_sigmoid=False, loss_weight=1.0
                ),
                loss_bbox=dict(type="L1Loss", loss_weight=1.0),
            ),
            train_cfg=dict(
                assigner=dict(
                    type="MaxIoUAssigner",
                    pos_iou_thr=0.5, neg_iou_thr=0.5,
                    min_pos_iou=0.5, match_low_quality=False, ignore_iof_thr=-1,
                ),
                sampler=dict(
                    type="RandomSampler", num=512, pos_fraction=0.25, add_gt_as_proposals=True
                ),
                pos_weight=-1, debug=False,
            ),
            test_cfg=dict(
                score_thr=0.05,
                nms=dict(type="nms", iou_threshold=0.5),
                max_per_img=100,
            ),
        ),
    ],
    train_cfg=dict(
        query_head=dict(
            assigner=dict(
                type="HungarianAssigner",
                match_costs=[
                    dict(type="FocalLossCost", weight=2.0),
                    dict(type="BBoxL1Cost", weight=5.0, box_format="xywh"),
                    dict(type="IoUCost", iou_mode="giou", weight=2.0),
                ],
            ),
            sampler=dict(type="PseudoSampler"),
        ),
    ),
    test_cfg=dict(
        query_head=dict(
            max_per_img=300,
            nms=dict(type="soft_nms", iou_threshold=0.8),
            score_thr=0.0,
        ),
    ),
)

# ── 데이터 파이프라인 ──────────────────────────────────────────
train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=False),
    dict(type="RandomFlip", prob=0.5),
    dict(
        type="RandomResize",
        scale=[(1333, 640), (1333, 800)],
        keep_ratio=True,
    ),
    dict(
        type="PhotoMetricDistortion",
        brightness_delta=32,
        contrast_range=(0.7, 1.3),
        saturation_range=(0.7, 1.3),
        hue_delta=18,
    ),
    dict(type="PackDetInputs"),
]

val_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(1333, 800), keep_ratio=True),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=False),
    dict(type="PackDetInputs"),
]

# ── 데이터셋 ──────────────────────────────────────────────────
train_dataloader = dict(
    batch_size=1,          # Co-DETR 메모리 사용량 높음
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True),
    dataset=dict(
        type="CocoDataset",
        data_root=DATA_ROOT,
        ann_file="train.json",
        data_prefix=dict(img="train/"),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="CocoDataset",
        data_root=DATA_ROOT,
        ann_file="val.json",
        data_prefix=dict(img="val/"),
        pipeline=val_pipeline,
    ),
)

test_dataloader = val_dataloader

val_evaluator = dict(
    type="CocoMetric",
    ann_file=DATA_ROOT + "val.json",
    metric=["bbox"],
)
test_evaluator = val_evaluator

# ── 스케줄 ────────────────────────────────────────────────────
max_epochs = 36

optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.05),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            "backbone": dict(lr_mult=0.1),
            "sampling_offsets": dict(lr_mult=0.1),
            "reference_points": dict(lr_mult=0.1),
        }
    ),
)

param_scheduler = [
    dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type="MultiStepLR", by_epoch=True, milestones=[24, 33], gamma=0.1),
]

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs, val_interval=1)
val_cfg   = dict(type="ValLoop")
test_cfg  = dict(type="TestLoop")

default_hooks = dict(
    checkpoint=dict(
        type="CheckpointHook",
        interval=1,
        max_keep_ckpts=3,
        save_best="coco/bbox_mAP",
    ),
    logger=dict(type="LoggerHook", interval=50),
)

work_dir  = "./work_dirs/co_detr_swin_l"
env_cfg   = dict(cudnn_benchmark=False, mp_cfg=dict(mp_start_method="fork"), dist_cfg=dict(backend="nccl"))
log_level = "INFO"
load_from = None
resume    = False
