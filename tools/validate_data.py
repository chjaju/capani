"""
데이터 변환 결과 검증 및 통계 출력

변환 전에 데이터 품질을 확인하는 용도
"""

import os
import json
import glob
import cv2
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path


def validate_json(data_root: str):
    """JSON 파일 파싱 오류 및 이상값 검사"""
    json_paths = sorted(glob.glob(
        os.path.join(data_root, "**", "*.json"), recursive=True
    ))

    stats = {
        "total": len(json_paths),
        "no_image": 0,
        "rejected": 0,
        "no_annotation": 0,
        "parse_error": 0,
        "polygon_only": 0,
        "box_only": 0,
        "both": 0,
    }

    class_counter  = Counter()
    region_counter = Counter()
    species_counter = Counter()
    breed_counter  = Counter()
    poly_point_counts = []
    bbox_areas = []

    for jp in json_paths:
        # 이미지 존재 확인
        img_path = jp.replace(".json", ".jpg")
        if not os.path.exists(img_path):
            stats["no_image"] += 1
            continue

        try:
            with open(jp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            stats["parse_error"] += 1
            continue

        if data.get("inspRejectYn", "N") == "Y":
            stats["rejected"] += 1
            continue

        meta = data.get("metaData", {})
        species_counter[meta.get("species", "unknown")] += 1
        region_counter[meta.get("region", "unknown")]   += 1
        breed_counter[meta.get("breed", "unknown")]     += 1

        items = data.get("labelingInfo", [])
        if not items:
            stats["no_annotation"] += 1
            continue

        has_poly = any("polygon" in it for it in items)
        has_box  = any("box"     in it for it in items)

        if has_poly and has_box:
            stats["both"] += 1
        elif has_poly:
            stats["polygon_only"] += 1
        elif has_box:
            stats["box_only"] += 1

        for item in items:
            if "polygon" in item:
                poly = item["polygon"]
                label = poly.get("label", "")
                class_counter[label] += 1

                loc = poly.get("location", [{}])[0]
                n_pts = sum(1 for k in loc if k.startswith("x"))
                poly_point_counts.append(n_pts)

            elif "box" in item:
                box = item["box"]
                loc = box.get("location", [{}])[0]
                w = loc.get("width", 0)
                h = loc.get("height", 0)
                bbox_areas.append(w * h)

    print("=" * 60)
    print("데이터 검증 결과")
    print("=" * 60)
    print(f"\n[파일 통계]")
    print(f"  전체 JSON:     {stats['total']:,}")
    print(f"  이미지 없음:   {stats['no_image']:,}")
    print(f"  검수 거절:     {stats['rejected']:,}")
    print(f"  어노테이션 없음: {stats['no_annotation']:,}")
    print(f"  파싱 오류:     {stats['parse_error']:,}")
    valid = stats['total'] - stats['no_image'] - stats['rejected'] - stats['no_annotation'] - stats['parse_error']
    print(f"  유효:          {valid:,}")

    print(f"\n[어노테이션 타입]")
    print(f"  폴리곤+박스:   {stats['both']:,}")
    print(f"  폴리곤만:      {stats['polygon_only']:,}")
    print(f"  박스만:        {stats['box_only']:,}")

    print(f"\n[클래스 분포]")
    for cls, cnt in class_counter.most_common():
        bar = "█" * min(50, cnt // max(1, max(class_counter.values()) // 50))
        print(f"  {cls:40s} {cnt:5d}  {bar}")

    print(f"\n[동물 종류]")
    for sp, cnt in species_counter.most_common():
        label = {"C": "고양이", "D": "강아지"}.get(sp, sp)
        print(f"  {label}: {cnt:,}")

    print(f"\n[신체 부위]")
    for region, cnt in region_counter.most_common():
        print(f"  {region}: {cnt:,}")

    if poly_point_counts:
        print(f"\n[폴리곤 포인트 수]")
        print(f"  최소: {min(poly_point_counts)}")
        print(f"  최대: {max(poly_point_counts)}")
        print(f"  평균: {np.mean(poly_point_counts):.1f}")

    if bbox_areas:
        print(f"\n[BBox 면적 (픽셀²)]")
        print(f"  최소: {min(bbox_areas):,}")
        print(f"  최대: {max(bbox_areas):,}")
        print(f"  평균: {np.mean(bbox_areas):,.0f}")
        print(f"  중앙값: {np.median(bbox_areas):,.0f}")
        tiny = sum(1 for a in bbox_areas if a < 32 * 32)
        print(f"  소형 병변 (< 32x32): {tiny:,}")

    print("\n" + "=" * 60)

    return class_counter


def visualize_sample(data_root: str, n_samples: int = 3, output_dir: str = "./outputs/samples"):
    """랜덤 샘플 시각화"""
    import random

    json_paths = glob.glob(os.path.join(data_root, "**", "*.json"), recursive=True)
    random.shuffle(json_paths)
    os.makedirs(output_dir, exist_ok=True)

    shown = 0
    for jp in json_paths:
        if shown >= n_samples:
            break

        img_path = jp.replace(".json", ".jpg")
        if not os.path.exists(img_path):
            continue

        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)

        if data.get("inspRejectYn", "N") == "Y":
            continue

        image = cv2.imread(img_path)
        if image is None:
            continue

        for item in data.get("labelingInfo", []):
            if "polygon" in item:
                poly = item["polygon"]
                loc  = poly.get("location", [{}])[0]
                pts  = []
                i = 1
                while f"x{i}" in loc:
                    pts.append([loc[f"x{i}"], loc[f"y{i}"]])
                    i += 1
                if pts:
                    pts = np.array(pts, dtype=np.int32)
                    cv2.polylines(image, [pts], True, (0, 255, 0), 2)
                    cv2.fillPoly(
                        image,
                        [pts],
                        (0, int(255 * 0.3), 0)
                    )

            elif "box" in item:
                box = item["box"]
                loc = box.get("location", [{}])[0]
                x, y, w, h = loc["x"], loc["y"], loc["width"], loc["height"]
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 2)
                label = box.get("label", "")
                cv2.putText(image, label, (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        out_path = os.path.join(output_dir, f"sample_{shown+1}.jpg")
        cv2.imwrite(out_path, image)
        print(f"샘플 저장: {out_path}")
        shown += 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        default="/Users/jujangchoi/capani/라벨링데이터",
    )
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--n_samples", type=int, default=3)
    args = parser.parse_args()

    validate_json(args.data_root)

    if args.visualize:
        print("\n샘플 시각화 중...")
        visualize_sample(args.data_root, n_samples=args.n_samples)
