"""
Cascade RCNN + Co-DETR WBF 앙상블
bbox + classification 결과를 Weighted Boxes Fusion으로 합산
"""

import numpy as np
from ensemble_boxes import weighted_boxes_fusion
from typing import List, Dict, Tuple


class DetectionEnsemble:
    def __init__(
        self,
        weights: List[float] = None,
        iou_thr: float = 0.55,
        skip_box_thr: float = 0.3,
        conf_type: str = "avg",
    ):
        self.weights      = weights
        self.iou_thr      = iou_thr
        self.skip_box_thr = skip_box_thr
        self.conf_type    = conf_type

    def run(
        self,
        predictions: List[Dict],
        img_w: int,
        img_h: int,
    ) -> Dict:
        """
        Args:
            predictions: 각 모델의 예측 결과
                [{'boxes': (N,4) xyxy, 'scores': (N,), 'labels': (N,)}, ...]
        Returns:
            {'boxes': (M,4) xyxy, 'scores': (M,), 'labels': (M,)}
        """
        boxes_list, scores_list, labels_list = [], [], []

        for pred in predictions:
            if len(pred["boxes"]) == 0:
                boxes_list.append(np.zeros((0, 4)))
                scores_list.append(np.array([]))
                labels_list.append(np.array([]))
                continue

            # 정규화
            normed = pred["boxes"].astype(float).copy()
            normed[:, 0] /= img_w
            normed[:, 1] /= img_h
            normed[:, 2] /= img_w
            normed[:, 3] /= img_h
            normed = np.clip(normed, 0.0, 1.0)

            boxes_list.append(normed)
            scores_list.append(pred["scores"])
            labels_list.append(pred["labels"])

        fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=self.weights,
            iou_thr=self.iou_thr,
            skip_box_thr=self.skip_box_thr,
            conf_type=self.conf_type,
        )

        if len(fused_boxes) == 0:
            return {"boxes": np.zeros((0, 4)), "scores": np.array([]), "labels": np.array([], dtype=int)}

        # 픽셀 좌표 복원
        fused_boxes[:, 0] *= img_w
        fused_boxes[:, 1] *= img_h
        fused_boxes[:, 2] *= img_w
        fused_boxes[:, 3] *= img_h

        return {
            "boxes":  fused_boxes,
            "scores": fused_scores,
            "labels": fused_labels.astype(int),
        }


def compute_model_weights(cascade_map: float, codetr_map: float) -> Tuple[float, float]:
    """val mAP 기반 앙상블 가중치 계산"""
    total = cascade_map + codetr_map
    w1, w2 = cascade_map / total, codetr_map / total
    print(f"앙상블 가중치 → Cascade RCNN: {w1:.3f} / Co-DETR: {w2:.3f}")
    return w1, w2
