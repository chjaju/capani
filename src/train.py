"""
학습 실행 스크립트

사용법:
    # Cascade Mask RCNN
    python src/train.py --config configs/cascade_maskrcnn_swin_l.py

    # Mask2Former
    python src/train.py --config configs/mask2former_swin_l.py

    # 멀티 GPU (4장)
    torchrun --nproc_per_node=4 src/train.py --config configs/cascade_maskrcnn_swin_l.py
"""

import argparse
import os
import subprocess
import sys


def patch_num_classes(config_path: str, num_classes: int):
    """
    학습 전 config의 NUM_CLASSES를 실제 클래스 수로 자동 수정
    """
    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()

    import re
    updated = re.sub(
        r"NUM_CLASSES\s*=\s*\d+",
        f"NUM_CLASSES = {num_classes}",
        content
    )

    with open(config_path, "w", encoding="utf-8") as f:
        f.write(updated)

    print(f"[config 수정] NUM_CLASSES = {num_classes}")


def get_num_classes(classes_json: str) -> int:
    import json
    with open(classes_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    return len(data["categories"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        required=True,
        help="MMDetection config 파일 경로"
    )
    parser.add_argument(
        "--classes_json",
        default="/Users/jujangchoi/capani/data/coco/classes.json",
        help="클래스 정보 JSON"
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="이어서 학습할 체크포인트 경로"
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        default=True,
        help="Mixed precision 학습 (기본 활성화)"
    )
    args = parser.parse_args()

    # 클래스 수 자동 반영
    if os.path.exists(args.classes_json):
        num_classes = get_num_classes(args.classes_json)
        patch_num_classes(args.config, num_classes)
    else:
        print(f"[경고] classes.json 없음: {args.classes_json}")
        print("  → convert_to_coco.py 먼저 실행하세요")
        sys.exit(1)

    # MMDetection train 실행
    cmd = [
        "python", "-m", "mmdet.tools.train",
        args.config,
    ]
    if args.resume:
        cmd += ["--resume", args.resume]
    if args.amp:
        cmd += ["--amp"]

    print(f"\n실행 명령: {' '.join(cmd)}\n")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
