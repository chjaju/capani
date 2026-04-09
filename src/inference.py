"""
반려동물 피부 질병 추론 파이프라인
Cascade RCNN + Co-DETR WBF 앙상블
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Union

from mmdet.apis import init_detector, inference_detector
from src.models.ensemble import DetectionEnsemble, compute_model_weights


CLASS_NAMES = {
    1: "A1_농피증",
    2: "A2_비듬_각질_상피성잔고리",
    3: "A3_구진_플라크",
    4: "A4_태선화_과다색소침착",
    5: "A5_미란_궤양",
    6: "A6_결절_종괴",
}

PALETTE = [
    (255,  82,   0),
    ( 82, 255,   0),
    (  0,  82, 255),
    (255, 200,   0),
    (  0, 200, 255),
    (200,   0, 255),
]


class SkinDiseasePredictor:
    def __init__(
        self,
        cascade_config: str,
        cascade_checkpoint: str,
        codetr_config: str,
        codetr_checkpoint: str,
        cascade_map: float = 0.5,
        codetr_map: float  = 0.5,
        score_thr: float   = 0.3,
        device: str        = "cuda:0",
    ):
        print("모델 로드 중...")
        self.cascade = init_detector(cascade_config, cascade_checkpoint, device=device)
        self.codetr  = init_detector(codetr_config,  codetr_checkpoint,  device=device)

        w1, w2 = compute_model_weights(cascade_map, codetr_map)
        self.ensemble  = DetectionEnsemble(weights=[w1, w2], iou_thr=0.55, skip_box_thr=score_thr)
        self.score_thr = score_thr
        print("준비 완료")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """CLAHE 피부 대비 강화"""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    def _parse_result(self, result) -> dict:
        pred   = result.pred_instances
        boxes  = pred.bboxes.cpu().numpy()
        scores = pred.scores.cpu().numpy()
        labels = pred.labels.cpu().numpy()

        keep = scores >= self.score_thr
        return {
            "boxes":  boxes[keep],
            "scores": scores[keep],
            "labels": labels[keep],
        }

    def predict(self, image_input: Union[str, np.ndarray]) -> dict:
        image = cv2.imread(image_input) if isinstance(image_input, str) else image_input.copy()
        img_h, img_w = image.shape[:2]
        enhanced = self.preprocess(image)

        cascade_pred = self._parse_result(inference_detector(self.cascade, enhanced))
        codetr_pred  = self._parse_result(inference_detector(self.codetr,  enhanced))

        result = self.ensemble.run([cascade_pred, codetr_pred], img_w=img_w, img_h=img_h)

        # label은 0-indexed → id는 1-indexed
        result["class_names"] = [
            CLASS_NAMES.get(int(lbl) + 1, f"Unknown({lbl})")
            for lbl in result["labels"]
        ]
        return result

    def visualize(self, image: np.ndarray, result: dict, output_path: str = None) -> np.ndarray:
        vis = image.copy()

        for i, (box, score, cls_name) in enumerate(
            zip(result["boxes"], result["scores"], result["class_names"])
        ):
            color = PALETTE[i % len(PALETTE)]
            x1, y1, x2, y2 = map(int, box)

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            label = f"{cls_name}  {score:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(vis, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(vis, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, vis)

        return vis


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--image",          required=True)
    parser.add_argument("--cascade_config", default="configs/cascade_maskrcnn_swin_l.py")
    parser.add_argument("--cascade_ckpt",   required=True)
    parser.add_argument("--codetr_config",  default="configs/co_detr_swin_l.py")
    parser.add_argument("--codetr_ckpt",    required=True)
    parser.add_argument("--output_dir",     default="./outputs")
    parser.add_argument("--score_thr",      type=float, default=0.3)
    args = parser.parse_args()

    predictor = SkinDiseasePredictor(
        cascade_config=args.cascade_config,
        cascade_checkpoint=args.cascade_ckpt,
        codetr_config=args.codetr_config,
        codetr_checkpoint=args.codetr_ckpt,
        score_thr=args.score_thr,
    )

    image  = cv2.imread(args.image)
    result = predictor.predict(image)

    print(f"\n[탐지 결과] {len(result['boxes'])}개 병변")
    for i, (cls, score, box) in enumerate(
        zip(result["class_names"], result["scores"], result["boxes"])
    ):
        print(f"  {i+1}. {cls} | 신뢰도: {score:.1%} | bbox: {[int(v) for v in box]}")

    img_name = Path(args.image).stem
    predictor.visualize(image, result, output_path=f"{args.output_dir}/{img_name}_result.jpg")
