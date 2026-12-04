"""MEDI-MERCY — 가이드 요구 지표와 산출물 보강 모듈.

train_entry.py 옆(sagemaker_training/)에 두고 import 한다. SageMaker
Training Job은 source_dir 전체를 올리므로 같은 폴더에 있으면 그대로 잡힌다.

이 모듈이 메우는 가이드 요구:

- §11 클래스별 AUROC와 Macro AUROC를 함께 제시한다
- §13 결과 표에 클래스별 AUROC·선택 에폭·학습 시간·실행 장치
- history.csv 규격의 val_macro_auroc, elapsed_seconds
- metrics.csv (가이드는 CSV를 요구한다. 기존 metrics.json과 별개로 쓴다)
- experiment_summary.json 의 "분할 파일 해시"
- metadata.json (가이드 §7: 크기 조정 방식과 정규화 평균·표준편차를 저장해
  서버에도 동일하게 적용한다)
- test_predictions.csv 의 가이드 열 이름

기획서 평가지표 중 Balanced Accuracy도 여기서 계산한다.

AUROC는 sklearn 없이 순위 기반(Mann-Whitney U)으로 계산한다. 컨테이너에
sklearn이 없을 수도 있고, 동점 처리만 맞추면 결과가 같다.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

# train_entry.py의 GUIDE_CLASSES와 같은 순서여야 한다.
GUIDE_CLASSES = ["NORMAL", "BACTERIAL_PNEUMONIA", "VIRAL_PNEUMONIA"]
# 가이드 test_predictions.csv가 요구하는 확률 열 이름
GUIDE_PROB_COLUMNS = ["p_normal", "p_bacterial", "p_viral"]


# --------------------------------------------------------------------------
# 지표
# --------------------------------------------------------------------------
def _average_ranks(values):
    """동점에 평균 순위를 준다. scipy.stats.rankdata(method='average')와 같다."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    rank_sums = np.bincount(inverse, weights=ranks)
    return (rank_sums / counts)[inverse]


def auroc_one_vs_rest(y_true, probabilities, num_classes=len(GUIDE_CLASSES)):
    """One-vs-Rest AUROC.

    가이드 §11: 클래스별 AUROC에는 해당 클래스의 예측 확률을 쓰고, 세 값을
    같은 비중으로 평균한 Macro AUROC를 함께 제시한다. 평가셋에 어떤 클래스가
    하나도 없으면 그 클래스의 AUROC는 계산할 수 없으므로 nan으로 둔다.

    반환: (macro_auroc, {클래스이름: auroc})
    """
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    per_class = {}
    for index in range(num_classes):
        positive = y_true == index
        n_positive = int(positive.sum())
        n_negative = int((~positive).sum())
        name = GUIDE_CLASSES[index]
        if n_positive == 0 or n_negative == 0:
            per_class[name] = float("nan")
            continue
        ranks = _average_ranks(probabilities[:, index])
        statistic = ranks[positive].sum() - n_positive * (n_positive + 1) / 2.0
        per_class[name] = float(statistic / (n_positive * n_negative))
    values = [v for v in per_class.values() if not np.isnan(v)]
    macro = float(np.mean(values)) if values else float("nan")
    return macro, per_class


def balanced_accuracy(y_true, y_pred, num_classes=len(GUIDE_CLASSES)):
    """클래스별 재현율의 평균. 기획서 평가지표 중 하나."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    recalls = []
    for index in range(num_classes):
        mask = y_true == index
        if mask.any():
            recalls.append(float((y_pred[mask] == index).mean()))
    return float(np.mean(recalls)) if recalls else float("nan")


def precision_recall_f1(y_true, y_pred, num_classes=len(GUIDE_CLASSES)):
    """클래스별 정밀도·재현율·F1과 지원 표본 수.

    가이드 §13: 특정 클래스를 한 번도 예측하지 않으면 정밀도 분모가 0이 될 수
    있다. 그 경우 0.0으로 두고 undefined 플래그를 함께 남긴다.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rows = []
    for index in range(num_classes):
        true_positive = int(((y_pred == index) & (y_true == index)).sum())
        false_positive = int(((y_pred == index) & (y_true != index)).sum())
        false_negative = int(((y_pred != index) & (y_true == index)).sum())
        predicted = true_positive + false_positive
        actual = true_positive + false_negative
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        rows.append({
            "class_name": GUIDE_CLASSES[index],
            "class_id": index,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support_images": actual,
            "predicted_count": predicted,
            "precision_undefined": predicted == 0,
        })
    return rows


# --------------------------------------------------------------------------
# 산출물
# --------------------------------------------------------------------------
def file_sha256(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_file_hashes(manifest_dir):
    """분할 파일 해시. experiment_summary.json이 요구한다."""
    manifest_dir = Path(manifest_dir)
    hashes = {}
    for path in sorted(manifest_dir.rglob("*.csv")) + sorted(manifest_dir.rglob("*.json")):
        hashes[str(path.relative_to(manifest_dir))] = {
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        }
    return hashes


def write_metrics_csv(path, evaluations, experiment_id, patient_counts=None):
    """가이드 metrics.csv.

    요구: 클래스와 평균 지표·영상 수·환자 수·실험 ID.

    evaluations: {"val": result_dict, "test": result_dict} 형태.
      result_dict은 train_entry.evaluate()의 반환값에 y_true/y_pred/
      probabilities가 들어 있어야 한다.
    patient_counts: {"val": 999, "test": 624} 처럼 split별 환자 수.
    """
    patient_counts = patient_counts or {}
    rows = []
    for split_name, result in evaluations.items():
        y_true = np.asarray(result["y_true"])
        y_pred = np.asarray(result["y_pred"])
        probabilities = np.asarray(result["probabilities"])
        macro_auroc, per_class_auroc = auroc_one_vs_rest(y_true, probabilities)

        for row in precision_recall_f1(y_true, y_pred):
            rows.append({
                "experiment_id": experiment_id,
                "split": split_name,
                "scope": "class",
                **row,
                "auroc": per_class_auroc[row["class_name"]],
                "images": int(len(y_true)),
                "patients": patient_counts.get(split_name),
            })

        class_rows = [r for r in rows
                      if r["split"] == split_name and r["scope"] == "class"]
        rows.append({
            "experiment_id": experiment_id,
            "split": split_name,
            "scope": "macro",
            "class_name": "MACRO",
            "class_id": -1,
            "precision": float(np.mean([r["precision"] for r in class_rows])),
            "recall": float(np.mean([r["recall"] for r in class_rows])),
            "f1": float(np.mean([r["f1"] for r in class_rows])),
            "support_images": int(len(y_true)),
            "predicted_count": int(len(y_pred)),
            "precision_undefined": any(r["precision_undefined"] for r in class_rows),
            "auroc": macro_auroc,
            "images": int(len(y_true)),
            "patients": patient_counts.get(split_name),
        })
        rows.append({
            "experiment_id": experiment_id,
            "split": split_name,
            "scope": "overall",
            "class_name": "BALANCED_ACCURACY",
            "class_id": -2,
            "precision": None,
            "recall": balanced_accuracy(y_true, y_pred),
            "f1": None,
            "support_images": int(len(y_true)),
            "predicted_count": int(len(y_pred)),
            "precision_undefined": False,
            "auroc": None,
            "images": int(len(y_true)),
            "patients": patient_counts.get(split_name),
        })

    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame


def write_guide_test_predictions(path, frame, result):
    """가이드 열 이름을 쓰는 test_predictions.csv.

    요구 열: relative_path, group, true_label, pred_label,
             p_normal, p_bacterial, p_viral

    기존 열(filename, patient, correct 등)도 함께 남긴다. 둘 다 만족시키는
    쪽이 안전하다.
    """
    probabilities = np.asarray(result["probabilities"])
    path_column = "relative_path" if "relative_path" in frame.columns else "filename"

    output = pd.DataFrame({
        "relative_path": frame[path_column].values,
        "group": frame["patient"].values,
        "true_label": frame["label"].values,
        "pred_label": [GUIDE_CLASSES[i] for i in result["y_pred"]],
    })
    for index, column in enumerate(GUIDE_PROB_COLUMNS):
        output[column] = probabilities[:, index].round(6)
    output["correct"] = output["true_label"] == output["pred_label"]
    output["filename"] = frame["filename"].values
    output["true_label_id"] = np.asarray(result["y_true"])
    output["pred_label_id"] = np.asarray(result["y_pred"])
    # 기존 train_entry.py가 쓰던 열 이름도 남긴다. 노트북 분석 코드가
    # prob_NORM 같은 이름을 참조하고 있으면 그대로 돌아간다.
    for index, name in enumerate(["NORM", "BACT", "VIRA"]):
        output[f"prob_{name}"] = probabilities[:, index].round(6)
    output.to_csv(path, index=False)
    return output


def write_metadata_json(path, preprocess_config, architecture, class_names):
    """가이드 §7 metadata.json.

    "크기 조정 방식과 정규화 평균·표준편차를 metadata.json에 저장하여
    서버에도 동일하게 적용한다."

    Endpoint와 EC2 API가 이 파일만 읽고 학습과 같은 전처리를 재현할 수 있게
    한다. preprocess_config.json 전문도 함께 넣어 둔다.
    """
    runtime = preprocess_config.get("runtime", {})
    baked = preprocess_config.get("baked", {})
    metadata = {
        "architecture": architecture,
        "classes": class_names,
        "input_size": preprocess_config.get("input_size"),
        "resize": {
            "target": preprocess_config.get("input_size"),
            "baked_steps": [s.get("name") for s in baked.get("steps", [])],
            "note": "크기 조정은 산출물 생성 시 이미 적용됨(baked)",
        },
        "to_rgb": "grayscale을 3채널로 복제. 색 정보를 만들지 않는다",
        "normalize": {
            "mean": runtime.get("imagenet_mean"),
            "std": runtime.get("imagenet_std"),
        },
        "runtime_steps": [s.get("name") for s in runtime.get("steps", [])],
        "augmentation": "none (15개 후보 비교에서 일관되게 성능 저하)",
        "preprocess_config": preprocess_config,
    }
    Path(path).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def write_experiment_summary(path, record, manifest_dir=None, extra=None):
    """가이드 experiment_summary.json.

    요구: 설정·시드·장치·버전·선택 에폭·분할 파일 해시.
    """
    hyperparameters = record.get("hyperparameters", {})
    summary = {
        "experiment_id": record.get("experiment_id"),
        "config": hyperparameters,
        "seed": hyperparameters.get("seed", record.get("seed")),
        "device": record.get("environment", {}).get("device"),
        "versions": record.get("environment", {}),
        "selected_epoch": record.get("best_epoch"),
        "split_file_hashes": split_file_hashes(manifest_dir) if manifest_dir else {},
        "elapsed_seconds": record.get("elapsed_seconds"),
        "architecture": record.get("architecture"),
        "pretrained_weights": record.get("pretrained_weights"),
        "images": record.get("images"),
        "patients": record.get("patients"),
    }
    if extra:
        summary.update(extra)
    Path(path).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
