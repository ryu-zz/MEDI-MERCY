# -*- coding: utf-8 -*-
"""test 중복 제거 보조 지표.

재학습하지 않는다. Training Job이 남긴 test_predictions.csv의 확률을 그대로
쓰고, 중복 행만 빼고 다시 집계한다.

가이드 §4가 "test에 중복이 발견되면 평가 전에 제외 규칙과 변경 내역을
확정한다"고 요구한다. 이 스크립트는 그 규칙을 "주 지표는 원본 전체, 보조로
중복 제거 지표를 함께 보고"로 구현한다.

사용법:

    python dedup_report.py \
        --predictions smoke_out/data/test_predictions.csv \
        --duplicates  smoke_out/duplicates.csv \
        --out         smoke_out/data/test_dedup_report

산출물:
    <out>.csv   비교표 (전체 / 중복제거, 이미지 단위 / 환자 단위)
    <out>.json  같은 내용 + 제외한 파일 목록
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

GUIDE_CLASSES = ["NORMAL", "BACTERIAL_PNEUMONIA", "VIRAL_PNEUMONIA"]
SHORT = {"NORMAL": "NORM", "BACTERIAL_PNEUMONIA": "BACT",
         "VIRAL_PNEUMONIA": "VIRA"}
PROB_COLUMNS = ["p_normal", "p_bacterial", "p_viral"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(GUIDE_CLASSES)}


# --- train_entry.py와 같은 계산식을 쓴다 (숫자를 직접 비교하기 위해) ---
def macro_f1(y_true, y_pred, num_classes=len(GUIDE_CLASSES)):
    scores = []
    for c in range(num_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)), scores


def balanced_accuracy(y_true, y_pred, num_classes=len(GUIDE_CLASSES)):
    recalls = []
    for c in range(num_classes):
        mask = y_true == c
        if mask.any():
            recalls.append(float((y_pred[mask] == c).mean()))
    return float(np.mean(recalls)) if recalls else float("nan")


def _average_ranks(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1)
    _, inverse, counts = np.unique(values, return_inverse=True,
                                   return_counts=True)
    rank_sums = np.bincount(inverse, weights=ranks)
    return (rank_sums / counts)[inverse]


def auroc_one_vs_rest(y_true, probabilities, num_classes=len(GUIDE_CLASSES)):
    per_class = {}
    for index in range(num_classes):
        positive = y_true == index
        n_positive, n_negative = int(positive.sum()), int((~positive).sum())
        name = GUIDE_CLASSES[index]
        if n_positive == 0 or n_negative == 0:
            per_class[name] = float("nan")
            continue
        ranks = _average_ranks(probabilities[:, index])
        statistic = ranks[positive].sum() - n_positive * (n_positive + 1) / 2.0
        per_class[name] = float(statistic / (n_positive * n_negative))
    values = [v for v in per_class.values() if not math.isnan(v)]
    return (float(np.mean(values)) if values else float("nan")), per_class


def per_class_recall(y_true, y_pred):
    out = {}
    for name, c in CLASS_TO_INDEX.items():
        mask = y_true == c
        out[SHORT[name]] = float((y_pred[mask] == c).mean()) if mask.any() else 0.0
    return out


# --------------------------------------------------------------------------
def summarize(frame, scope_label):
    """이미지 단위와 환자 단위 지표를 한 번에 낸다."""
    y_true = frame["true_label"].map(CLASS_TO_INDEX).to_numpy()
    probabilities = frame[PROB_COLUMNS].to_numpy(dtype=float)
    # pred_label을 믿지 않고 확률에서 다시 구한다 (자기 일관성)
    y_pred = probabilities.argmax(axis=1)

    image_f1, _ = macro_f1(y_true, y_pred)
    image_auroc, image_per_class_auroc = auroc_one_vs_rest(y_true, probabilities)
    rows = [{
        "scope": scope_label,
        "unit": "image",
        "n": int(len(frame)),
        "macro_f1": image_f1,
        "macro_auroc": image_auroc,
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "accuracy": float((y_pred == y_true).mean()),
        **{f"recall_{k}": v for k, v in per_class_recall(y_true, y_pred).items()},
        **{f"auroc_{SHORT[k]}": v for k, v in image_per_class_auroc.items()},
    }]

    grouped = frame.groupby("group", sort=True)
    patient_probabilities = grouped[PROB_COLUMNS].mean().to_numpy(dtype=float)
    patient_true = grouped["true_label"].first().map(CLASS_TO_INDEX).to_numpy()
    patient_pred = patient_probabilities.argmax(axis=1)

    label_spread = grouped["true_label"].nunique()
    if (label_spread > 1).any():
        raise RuntimeError(
            f"라벨이 섞인 group {int((label_spread > 1).sum())}개. "
            f"환자 단위 집계가 성립하지 않는다")

    patient_f1, _ = macro_f1(patient_true, patient_pred)
    patient_auroc, patient_per_class_auroc = auroc_one_vs_rest(
        patient_true, patient_probabilities)
    rows.append({
        "scope": scope_label,
        "unit": "patient",
        "n": int(len(patient_true)),
        "macro_f1": patient_f1,
        "macro_auroc": patient_auroc,
        "balanced_accuracy": balanced_accuracy(patient_true, patient_pred),
        "accuracy": float((patient_pred == patient_true).mean()),
        **{f"recall_{k}": v
           for k, v in per_class_recall(patient_true, patient_pred).items()},
        **{f"auroc_{SHORT[k]}": v for k, v in patient_per_class_auroc.items()},
    })
    return rows


def choose_dropped(duplicates, split="test"):
    """중복군마다 파일명 정렬 순 첫 장을 남기고 나머지를 제외 대상으로 만든다.

    규칙을 파일명 정렬로 고정해 둔다. 어느 장을 남길지 임의로 고르면 재현이
    안 된다.
    """
    dropped, kept = [], []
    subset = duplicates[duplicates["splits"] == split]
    for row in subset.itertuples():
        names = sorted(Path(p.strip()).name for p in str(row.files).split("|"))
        kept.append(names[0])
        dropped.extend(names[1:])
    return dropped, kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--duplicates", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions)
    duplicates = pd.read_csv(args.duplicates)

    needed = {"relative_path", "group", "true_label"} | set(PROB_COLUMNS)
    missing = needed - set(predictions.columns)
    if missing:
        raise KeyError(f"test_predictions.csv에 없는 열: {sorted(missing)}")

    if "filename" in predictions.columns:
        names = predictions["filename"].astype(str)
    else:
        names = predictions["relative_path"].map(lambda p: Path(str(p)).name)
    predictions = predictions.assign(_name=names)

    dropped, kept = choose_dropped(duplicates, split=args.split)
    unmatched = sorted(set(dropped) - set(predictions["_name"]))
    mask = predictions["_name"].isin(dropped)
    deduped = predictions[~mask].reset_index(drop=True)

    print(f"예측 {len(predictions)}행 | 중복군 {len(kept)}개 | "
          f"제외 대상 {len(dropped)}장 | 실제 제외 {int(mask.sum())}장 "
          f"-> 남은 {len(deduped)}행")
    if unmatched:
        print(f"[경고] 예측 CSV에서 못 찾은 제외 대상 {len(unmatched)}장: "
              f"{unmatched[:5]}")

    rows = summarize(predictions, "full") + summarize(deduped, "deduped")
    table = pd.DataFrame(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out.with_suffix(".csv"), index=False)

    core = ["scope", "unit", "n", "macro_f1", "macro_auroc",
            "balanced_accuracy", "recall_NORM", "recall_BACT", "recall_VIRA"]
    print()
    print(table[core].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n차이 (deduped - full)")
    for unit in ("image", "patient"):
        a = table[(table["scope"] == "full") & (table["unit"] == unit)].iloc[0]
        b = table[(table["scope"] == "deduped") & (table["unit"] == unit)].iloc[0]
        print(f"  {unit:8s} macro_f1 {b['macro_f1'] - a['macro_f1']:+.4f} | "
              f"macro_auroc {b['macro_auroc'] - a['macro_auroc']:+.4f} | "
              f"balanced_acc "
              f"{b['balanced_accuracy'] - a['balanced_accuracy']:+.4f} | "
              f"n {int(a['n'])} -> {int(b['n'])}")

    payload = {
        "rule": ("주 지표는 원본 test 전체. 보조로 중복 제거 지표를 병기한다. "
                 "중복군마다 파일명 정렬 순 첫 장을 남긴다."),
        "split": args.split,
        "duplicate_groups": len(kept),
        "kept_files": kept,
        "dropped_files": dropped,
        "unmatched_files": unmatched,
        "rows_full": int(len(predictions)),
        "rows_deduped": int(len(deduped)),
        "metrics": rows,
    }
    out.with_suffix(".json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out.with_suffix('.csv')} / {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
