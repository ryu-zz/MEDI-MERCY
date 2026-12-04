"""MEDI-MERCY — SageMaker Training Job 엔트리포인트.

가이드 요구사항: 학습은 SageMaker Training Job에서 실행한다.

## 입력 채널

    dataset/  medi_mercy_output.zip   STEP 4가 만든 제품 산출물
    weights/  resnet18_imagenet.pth   ImageNet 사전학습 가중치

사전학습 가중치를 채널로 받는 이유: Training Job 컨테이너에는 인터넷이 없다.
`models.resnet18(weights=DEFAULT)`는 download.pytorch.org에 접속하려 하므로
여기서 쓸 수 없다.

## 제품 산출물로 학습한다

원본 5856장(1.15 GB)이 아니라 STEP 4가 만든 전처리 완료 데이터셋(79 MB)을
입력으로 쓴다. 두 가지를 동시에 확인하려는 것이다.

1. 가이드의 아키텍처 요구(S3 -> Training Job)
2. **제품 산출물이 실제로 학습에 쓸 수 있는가** — 사용자가 받아서 할 일을
   똑같이 해본다

노트북 학습과 완전히 같은 숫자가 나오지는 않는다. 산출물은 전처리 결과를
JPEG로 한 번 더 저장하므로 평균 0.69/255(0.27%)의 재양자화 오차가 있다.
그 차이가 seed 변동(약 0.005) 안에 들어오는지 보는 것이 이 작업의 측정 목표다.

## 클래스 번호는 가이드를 따른다

가이드 표: 0 NORMAL / 1 BACTERIAL_PNEUMONIA / 2 VIRAL_PNEUMONIA

노트북 실험은 알파벳 순(0 BACTERIAL / 1 NORMAL / 2 VIRAL)을 썼다. 지표는
이름과 번호를 일관되게 써서 영향이 없었지만, Endpoint와 API에서는 번호가
그대로 외부에 나가므로 여기서 가이드 순서로 맞춘다. 라벨은 항상 매니페스트의
**이름**에서 읽고, 번호는 아래 GUIDE_CLASSES 순서로만 만든다.

## test 평가에 대한 사전 약속

이 작업은 학습이 끝난 뒤 test를 1회 평가한다. 설정은 노트북에서 val로만 골라
이미 동결했고(`final/final_model_spec.json`), 이 스크립트는 그 설정을 그대로
받는다. 즉 test를 보고 바꿀 것이 남아 있지 않다. 어떤 숫자가 나오든 그대로
보고한다. 결과를 보고 설정을 고치면 그 숫자는 일반화 성능이 아니게 된다.

## 가이드 산출물 규격을 맞춘다

가이드 §11·§13이 요구하는 AUROC가 빠져 있었다. 확률은 이미 계산하고 있으므로
순위 기반(Mann-Whitney U)으로 One-vs-Rest AUROC를 구해 history와 metrics에
넣는다. sklearn을 쓰지 않는다 — 컨테이너에 없을 수 있고, 동점 처리만 맞추면
결과가 같다.

가이드가 이름으로 요구하는 파일을 모두 쓴다.

    metrics.csv               클래스별·평균 지표, 영상 수, 환자 수, 실험 ID
    experiment_summary.json   설정·시드·장치·버전·선택 에폭·분할 파일 해시
    metadata.json             크기 조정 방식과 정규화 평균·표준편차 (§7)
    history.csv               val_macro_auroc, elapsed_seconds 포함
    test_predictions.csv      relative_path, group, true_label, pred_label,
                              p_normal, p_bacterial, p_viral

기존 metrics.json과 prob_NORM 계열 열도 그대로 남긴다. 노트북 분석 코드가
그 이름을 참조하고 있으면 깨지지 않게 둔다.

## 분할 누수 검사를 실제로 작동하게 고친다

환자 키가 `dev::im::0125` / `test::im::0001`처럼 풀 이름으로 네임스페이스가
나뉘어 있다. 그래서 아래 검사는 정의상 통과하며 아무것도 증명하지 않았다.

    if (train_patients | val_patients) & test_patients:  # 항상 공집합

네임스페이스를 나눈 것 자체는 맞는 선택이다. 원천 데이터의 train과 test는
personN 번호 공간이 독립이라 `person1_bacteria`가 양쪽에 있어도 같은 환자라는
보장이 없다. 다만 그러면 키 비교로 중복을 잡을 수단이 사라진다.

가이드 §4도 "해시 일치와 동일 환자는 다른 조건"이라고 구분하고, test에 중복
영상이 있으면 평가 전에 처리하라고 요구한다. 그래서 키 검사가 공허한지를
먼저 보고하고, 내용 기반 sha256 완전 중복 검사를 대신 돌린다. 근사 중복까지
보려면 STEP 1c의 64x64 상관 도구를 별도로 돌려야 한다.
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# 가이드 표의 번호 순서. 바꾸지 않는다.
GUIDE_CLASSES = ["NORMAL", "BACTERIAL_PNEUMONIA", "VIRAL_PNEUMONIA"]
GUIDE_DISPLAY = {"NORMAL": "정상",
                 "BACTERIAL_PNEUMONIA": "세균성 폐렴",
                 "VIRAL_PNEUMONIA": "바이러스성 폐렴"}
CLASS_TO_INDEX = {name: i for i, name in enumerate(GUIDE_CLASSES)}
SHORT = {"NORMAL": "NORM", "BACTERIAL_PNEUMONIA": "BACT",
         "VIRAL_PNEUMONIA": "VIRA"}
# 가이드 test_predictions.csv가 요구하는 확률 열 이름 (GUIDE_CLASSES와 같은 순서)
GUIDE_PROB_COLUMNS = ["p_normal", "p_bacterial", "p_viral"]

# 동률일 때의 선택 규칙. 가이드 §7이 미리 고정하라고 요구한다.
TIE_BREAK_RULE = "val image Macro-F1 최고. 동률이면 더 이른 에폭을 쓴다(> 비교)"

# (생성 함수, 출력층 속성 이름)
# 가이드의 기준 모델은 resnet18이다. 나머지는 "같은 평가 조건에서 모델을
# 비교"하라는 가이드의 분석 항목을 위해 열어 둔 것이고, 쓰려면 해당 구조의
# ImageNet 가중치를 weights 채널에 {backbone}_imagenet.pth 이름으로 올려야 한다.
BACKBONES = {
    "resnet18": (models.resnet18, "fc"),
    "resnet50": (models.resnet50, "fc"),
    "densenet121": (models.densenet121, "classifier"),
}


# --------------------------------------------------------------------------
# 지표
# --------------------------------------------------------------------------
def macro_f1(y_true, y_pred, num_classes=len(GUIDE_CLASSES)):
    scores = []
    for c in range(num_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)), scores


def per_class_recall(y_true, y_pred):
    out = {}
    for name, c in CLASS_TO_INDEX.items():
        mask = y_true == c
        out[SHORT[name]] = float((y_pred[mask] == c).mean()) if mask.any() else 0.0
    return out


def balanced_accuracy(y_true, y_pred, num_classes=len(GUIDE_CLASSES)):
    """클래스별 재현율의 평균. 기획서 평가지표 중 하나.

    표본이 없는 클래스는 평균에서 제외한다. 0으로 넣으면 평가셋에 없는
    클래스가 점수를 끌어내린다.
    """
    recalls = []
    for c in range(num_classes):
        mask = y_true == c
        if mask.any():
            recalls.append(float((y_pred[mask] == c).mean()))
    return float(np.mean(recalls)) if recalls else float("nan")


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
    같은 비중으로 평균한 Macro AUROC를 함께 제시한다. 0.5는 무작위 순위
    수준이며, 0.9가 영상 90%를 맞혔다는 뜻은 아니다.

    평가셋에 어떤 클래스가 하나도 없으면 그 클래스의 AUROC는 계산할 수 없다.
    nan으로 두고 Macro 평균에서 제외한다.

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
    values = [v for v in per_class.values() if not math.isnan(v)]
    macro = float(np.mean(values)) if values else float("nan")
    return macro, per_class


def precision_recall_f1_rows(y_true, y_pred, num_classes=len(GUIDE_CLASSES)):
    """클래스별 정밀도·재현율·F1과 지원 표본 수.

    가이드 §13: 특정 클래스를 한 번도 예측하지 않으면 정밀도 분모가 0이 될 수
    있다. 처리 규칙을 정하고 그 사실을 별도로 기록한다 — 0.0으로 두고
    precision_undefined 플래그를 남긴다.
    """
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


def confusion(y_true, y_pred, num_classes=len(GUIDE_CLASSES)):
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    return matrix


def patient_aggregate(probabilities, patients, y_true):
    """환자별로 확률을 평균한다.

    환자당 이미지 수가 클래스마다 다르다(이 데이터셋 test에서 세균성 3.14장
    vs 정상 1.16장). 이미지 단위 지표는 사진을 여러 장 찍은 환자에게 자동으로
    더 큰 가중치를 준다. 두 지표를 함께 봐야 한다.

    그룹의 정답은 first()로 읽는다. 그룹이 라벨 단일이어야 성립하므로
    여기서 확인한다. STEP 1c에서 personN 단독을 키로 쓰면 혼합 라벨 그룹이
    809쌍 생긴다는 것을 확인했으니, 그 조건이 깨지면 조용히 넘기지 않는다.
    """
    frame = pd.DataFrame(probabilities, columns=GUIDE_CLASSES)
    frame["patient"] = patients
    frame["target"] = y_true
    grouped = frame.groupby("patient", sort=True)

    label_counts = grouped["target"].nunique()
    mixed = label_counts[label_counts > 1]
    if len(mixed):
        raise RuntimeError(
            f"라벨이 섞인 환자 그룹 {len(mixed)}개. 환자 단위 집계가 성립하지 "
            f"않는다. 그룹 키에 라벨이 포함돼야 한다. 예: {list(mixed.index[:3])}"
        )

    mean_probabilities = grouped[GUIDE_CLASSES].mean().values
    targets = grouped["target"].first().values
    return mean_probabilities.argmax(axis=1), targets


# --------------------------------------------------------------------------
# 재현성 — 해시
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
    if not manifest_dir.exists():
        return {}
    hashes = {}
    paths = sorted(manifest_dir.rglob("*.csv")) + sorted(manifest_dir.rglob("*.json"))
    for path in paths:
        hashes[str(path.relative_to(manifest_dir))] = {
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        }
    return hashes


def audit_split_integrity(frames, bundle_root, scan_duplicates=True):
    """분할 누수를 실제로 검사한다.

    1. 키 비교: 환자 키가 풀 이름으로 네임스페이스가 나뉘어 있으면 교집합이
       정의상 공집합이다. 그 사실을 감지해서 "검사 불가"로 보고한다.
       통과했다고 말하지 않는다.
    2. 내용 비교: 구워진 이미지의 sha256으로 완전 중복을 찾는다. 분할을
       가로지르는 중복이 있으면 평가가 과대평가된다.

    반환: 보고용 딕셔너리. 치명적 누수는 예외를 던진다.
    """
    report = {}
    keys = {name: set(frame["patient"]) for name, frame in frames.items()}

    # ---- 1. 키 비교 ----
    train_val = keys["train"] & keys["val"]
    if train_val:
        raise RuntimeError(f"train-val 환자 누수 {len(train_val)}건: "
                           f"{sorted(train_val)[:5]}")
    report["train_val_key_overlap"] = 0

    def namespace(key):
        text = str(key)
        return text.split("::", 1)[0] if "::" in text else None

    dev_namespaces = {namespace(k) for k in keys["train"] | keys["val"]}
    test_namespaces = {namespace(k) for k in keys["test"]}
    disjoint_by_construction = (
        None not in dev_namespaces and None not in test_namespaces
        and not (dev_namespaces & test_namespaces)
    )
    report["dev_namespaces"] = sorted(n for n in dev_namespaces if n)
    report["test_namespaces"] = sorted(n for n in test_namespaces if n)
    report["dev_test_key_check_meaningful"] = not disjoint_by_construction

    if disjoint_by_construction:
        print("[검증] train-val 환자 누수 0건 (키 비교 유효)")
        print(f"[검증] dev-test 키 비교는 성립하지 않는다 — 네임스페이스가 "
              f"{report['dev_namespaces']} 대 {report['test_namespaces']}로 "
              f"분리돼 교집합이 정의상 공집합이다. 내용 기반으로 확인한다.")
    else:
        dev_test = (keys["train"] | keys["val"]) & keys["test"]
        report["dev_test_key_overlap"] = len(dev_test)
        if dev_test:
            raise RuntimeError(f"dev-test 환자 누수 {len(dev_test)}건: "
                               f"{sorted(dev_test)[:5]}")
        print("[검증] train-val, dev-test 환자 누수 0건 (키 비교 유효)")

    print(f"[검증] 환자 수 train {len(keys['train'])} / val {len(keys['val'])} "
          f"/ test {len(keys['test'])}명")

    # ---- 2. 내용 비교 ----
    if not scan_duplicates:
        report["duplicate_scan"] = "skipped"
        return report

    started = time.time()
    digest_to_entries = defaultdict(list)
    unreadable = []
    for split_name, frame in frames.items():
        for relative in frame["preprocessed_path"]:
            path = bundle_root / relative
            try:
                digest_to_entries[file_sha256(path)].append((split_name, relative))
            except OSError as error:
                unreadable.append({"path": str(relative), "error": str(error)})

    within, across = [], []
    for digest, entries in digest_to_entries.items():
        if len(entries) < 2:
            continue
        splits = {split_name for split_name, _ in entries}
        record = {"sha256": digest,
                  "files": [{"split": s, "path": p} for s, p in entries]}
        (across if len(splits) > 1 else within).append(record)

    report["duplicate_scan"] = {
        "hashed_files": sum(len(v) for v in digest_to_entries.values()),
        "unique_hashes": len(digest_to_entries),
        "duplicate_within_split": len(within),
        "duplicate_across_split": len(across),
        "unreadable": unreadable,
        "seconds": round(time.time() - started, 1),
        "examples_across_split": across[:10],
        "note": ("구워진 이미지의 sha256 완전 일치만 본다. 근사 중복(재촬영, "
                 "크롭 차이)은 잡지 못한다. 그쪽은 STEP 1c의 64x64 상관 검사를 "
                 "별도로 돌려야 한다."),
    }

    print(f"[검증] sha256 중복 검사 {report['duplicate_scan']['hashed_files']}장 "
          f"{report['duplicate_scan']['seconds']}초 | "
          f"분할 내 {len(within)}건 / 분할 간 {len(across)}건")
    if across:
        print("[경고] 분할을 가로지르는 완전 중복이 있다. test 점수가 "
              "과대평가된다. 가이드 §4에 따라 제외 규칙과 변경 내역을 "
              "확정해야 한다. 예시:")
        for record in across[:5]:
            print("        " + " <-> ".join(
                f"{f['split']}:{f['path']}" for f in record["files"]))
    if unreadable:
        print(f"[경고] 읽기 실패 {len(unreadable)}건")
    return report


# --------------------------------------------------------------------------
# 데이터
# --------------------------------------------------------------------------
class BakedDataset(Dataset):
    """STEP 4가 구운 이미지를 읽는다.

    결정적 전처리(resize)는 이미 적용돼 있다. 남은 단계만 적용한다.
    무작위 증강은 없다 — 15개 후보 비교에서 증강이 일관되게 성능을 떨어뜨렸다.
    """

    def __init__(self, frame, bundle_root, mean, std):
        self.paths = [bundle_root / p for p in frame["preprocessed_path"]]
        self.targets = [CLASS_TO_INDEX[label] for label in frame["label"]]
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), self.targets[index]


def unpack_dataset(channel_dir, work_dir):
    archives = sorted(Path(channel_dir).rglob("*.zip"))
    if not archives:
        raise FileNotFoundError(f"dataset 채널에 zip이 없다: {channel_dir}")
    archive_path = archives[0]
    print(f"[데이터] 압축 해제 {archive_path.name} "
          f"({archive_path.stat().st_size / 1024 ** 2:.1f} MB)")
    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        broken = archive.testzip()
        if broken is not None:
            raise RuntimeError(f"손상된 항목: {broken}")
        base = work_dir.resolve()
        for item in archive.infolist():
            target = (work_dir / item.filename).resolve()
            if target != base and base not in target.parents:
                raise RuntimeError(f"안전하지 않은 경로: {item.filename}")
        archive.extractall(work_dir)
    roots = [p for p in work_dir.rglob("preprocess_config.json")]
    if not roots:
        raise FileNotFoundError("preprocess_config.json을 찾을 수 없다")
    return roots[0].parent


def smoke_test_product_dataloader(bundle_root):
    """산출물에 들어 있는 dataloader.py가 새 환경에서 동작하는지 확인한다.

    학습에는 쓰지 않는다. 학습은 가이드 클래스 순서를 쓰고, 산출물의
    dataloader는 실험 당시의 알파벳 순서를 쓰기 때문이다. 사용자가 받아서
    바로 실행할 파일이므로 여기서 한 번 돌려 본다.
    """
    sys.path.insert(0, str(bundle_root))
    try:
        import dataloader as product_loader
        dataset = product_loader.PreprocessedCXRDataset("val")
        tensor, target = dataset[0]
        weights = product_loader.class_weights(power=0.5)
        print(f"[산출물 점검] dataloader.py 정상 — val {len(dataset)}장, "
              f"텐서 {tuple(tensor.shape)}, 클래스 {product_loader.CLASSES}, "
              f"가중치 {[round(w, 4) for w in weights.tolist()]}")
        return {"ok": True, "classes": product_loader.CLASSES,
                "val_images": len(dataset), "tensor_shape": list(tensor.shape)}
    except Exception as error:                      # noqa: BLE001
        print(f"[산출물 점검] 실패: {type(error).__name__}: {error}")
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}
    finally:
        sys.path.pop(0)
        sys.modules.pop("dataloader", None)


# --------------------------------------------------------------------------
# 평가
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, criterion, device, patients=None):
    model.eval()
    probability_chunks, target_chunks = [], []
    total_loss, seen = 0.0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        total_loss += criterion(logits, targets).item() * targets.size(0)
        seen += targets.size(0)
        probability_chunks.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        target_chunks.append(targets.cpu().numpy())
    probabilities = np.concatenate(probability_chunks)
    y_true = np.concatenate(target_chunks)
    y_pred = probabilities.argmax(axis=1)
    image_f1, per_class_f1 = macro_f1(y_true, y_pred)
    macro_auroc, per_class_auroc = auroc_one_vs_rest(y_true, probabilities)
    result = {
        "loss": total_loss / max(1, seen),
        "image_macro_f1": image_f1,
        "accuracy": float((y_pred == y_true).mean()),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "macro_auroc": macro_auroc,
        "per_class_auroc": {SHORT[n]: per_class_auroc[n] for n in GUIDE_CLASSES},
        "per_class_f1": {SHORT[n]: per_class_f1[i]
                         for n, i in CLASS_TO_INDEX.items()},
        "per_class_recall": per_class_recall(y_true, y_pred),
        "confusion_matrix": confusion(y_true, y_pred).tolist(),
        "probabilities": probabilities,
        "y_true": y_true,
        "y_pred": y_pred,
    }
    if patients is not None:
        patient_pred, patient_true = patient_aggregate(
            probabilities, patients, y_true
        )
        result["patient_macro_f1"] = macro_f1(patient_true, patient_pred)[0]
        result["patient_balanced_accuracy"] = balanced_accuracy(
            patient_true, patient_pred
        )
        result["patient_count"] = int(len(patient_true))
    return result


# --------------------------------------------------------------------------
# 산출물 쓰기
# --------------------------------------------------------------------------
def write_metrics_csv(path, evaluations, experiment_id, patient_counts=None):
    """가이드 metrics.csv.

    요구: 클래스와 평균 지표·영상 수·환자 수·실험 ID.

    evaluations: {"val": result, "test": result} 형태. result는 evaluate()의
    반환값이어야 한다.
    """
    patient_counts = patient_counts or {}
    rows = []
    for split_name, result in evaluations.items():
        y_true = np.asarray(result["y_true"])
        y_pred = np.asarray(result["y_pred"])
        per_class_auroc = result["per_class_auroc"]
        images = int(len(y_true))
        patients = patient_counts.get(split_name)

        class_rows = precision_recall_f1_rows(y_true, y_pred)
        for row in class_rows:
            rows.append({
                "experiment_id": experiment_id,
                "split": split_name,
                "scope": "class",
                **row,
                "auroc": per_class_auroc[SHORT[row["class_name"]]],
                "images": images,
                "patients": patients,
            })

        rows.append({
            "experiment_id": experiment_id,
            "split": split_name,
            "scope": "macro",
            "class_name": "MACRO",
            "class_id": -1,
            "precision": float(np.mean([r["precision"] for r in class_rows])),
            "recall": float(np.mean([r["recall"] for r in class_rows])),
            "f1": result["image_macro_f1"],
            "support_images": images,
            "predicted_count": images,
            "precision_undefined": any(r["precision_undefined"]
                                       for r in class_rows),
            "auroc": result["macro_auroc"],
            "images": images,
            "patients": patients,
        })
        rows.append({
            "experiment_id": experiment_id,
            "split": split_name,
            "scope": "overall",
            "class_name": "BALANCED_ACCURACY",
            "class_id": -2,
            "precision": None,
            "recall": result["balanced_accuracy"],
            "f1": None,
            "support_images": images,
            "predicted_count": images,
            "precision_undefined": False,
            "auroc": None,
            "images": images,
            "patients": patients,
        })
        if "patient_macro_f1" in result:
            rows.append({
                "experiment_id": experiment_id,
                "split": split_name,
                "scope": "patient_macro",
                "class_name": "PATIENT_MACRO",
                "class_id": -3,
                "precision": None,
                "recall": result.get("patient_balanced_accuracy"),
                "f1": result["patient_macro_f1"],
                "support_images": images,
                "predicted_count": result.get("patient_count"),
                "precision_undefined": False,
                "auroc": None,
                "images": images,
                "patients": patients,
            })

    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame


def write_guide_test_predictions(path, frame, result):
    """가이드 열 이름을 쓰는 test_predictions.csv.

    요구 열: relative_path, group, true_label, pred_label,
             p_normal, p_bacterial, p_viral

    기존 열(filename, correct, prob_NORM 계열)도 함께 남긴다. 노트북 분석
    코드가 그 이름을 참조하고 있으면 깨지지 않게 둔다.
    """
    probabilities = np.asarray(result["probabilities"])
    for column in ("relative_path", "preprocessed_path", "filename"):
        if column in frame.columns:
            path_column = column
            break
    else:
        raise KeyError("경로 열을 찾을 수 없다 "
                       "(relative_path / preprocessed_path / filename)")

    output = pd.DataFrame({
        "relative_path": frame[path_column].values,
        "group": frame["patient"].values,
        "true_label": frame["label"].values,
        "pred_label": [GUIDE_CLASSES[i] for i in result["y_pred"]],
    })
    for index, column in enumerate(GUIDE_PROB_COLUMNS):
        output[column] = probabilities[:, index].round(6)
    output["correct"] = output["true_label"] == output["pred_label"]
    output["true_label_id"] = np.asarray(result["y_true"])
    output["pred_label_id"] = np.asarray(result["y_pred"])
    if "filename" in frame.columns:
        output["filename"] = frame["filename"].values
    for index, name in enumerate(GUIDE_CLASSES):
        output[f"prob_{SHORT[name]}"] = probabilities[:, index].round(6)
    output.to_csv(path, index=False)
    return output


def write_metadata_json(path, preprocess_config, architecture, input_size):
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
        "classes": GUIDE_CLASSES,
        "class_display": GUIDE_DISPLAY,
        "class_index_order": "가이드 표 기준 (0 NORMAL / 1 BACTERIAL / 2 VIRAL)",
        "input_size": input_size,
        "resize": {
            "target": input_size,
            "baked_steps": [s.get("name") for s in baked.get("steps", [])],
            "note": "크기 조정은 산출물 생성 시 이미 적용됨(baked)",
        },
        "to_rgb": "grayscale을 3채널로 복제. 없던 색 정보를 만들지 않는다",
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


def write_experiment_summary(path, record, manifest_dir=None):
    """가이드 experiment_summary.json.

    요구: 설정·시드·장치·버전·선택 에폭·분할 파일 해시.
    """
    hyperparameters = record.get("hyperparameters", {})
    summary = {
        "experiment_id": record.get("experiment_id"),
        "config": hyperparameters,
        "seed": hyperparameters.get("seed"),
        "device": record.get("environment", {}).get("device"),
        "versions": record.get("environment", {}),
        "selected_epoch": record.get("best_epoch"),
        "selection_rule": TIE_BREAK_RULE,
        "selection_split": "val only. test는 선택에 쓰지 않았다",
        "split_file_hashes": split_file_hashes(manifest_dir) if manifest_dir else {},
        "split_integrity": record.get("split_integrity"),
        "architecture": record.get("architecture"),
        "pretrained_weights": record.get("pretrained_weights"),
        "images": record.get("images"),
        "patients": record.get("patients"),
        "elapsed_seconds": record.get("elapsed_seconds"),
        "smoke": record.get("smoke"),
    }
    Path(path).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def resolve_experiment_id(args):
    """SageMaker 작업 이름을 실험 ID로 쓴다. 없으면 설정에서 만든다."""
    name = os.environ.get("TRAINING_JOB_NAME")
    if not name:
        raw = os.environ.get("SM_TRAINING_ENV")
        if raw:
            try:
                name = json.loads(raw).get("job_name")
            except (ValueError, AttributeError):
                name = None
    return name or f"local-{args.backbone}-seed{args.seed}"


# --------------------------------------------------------------------------
def parse_bool(value):
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def build_amp_tools(enabled):
    """torch 버전에 따라 AMP API 위치가 다르다.

    `torch.amp.GradScaler`는 torch 2.3에서 추가됐다. SageMaker의
    `pytorch-training:2.2-gpu-py310` 컨테이너는 torch 2.2.0이므로
    `torch.cuda.amp.GradScaler`를 써야 한다. 반대로 최신 torch에서는
    `torch.cuda.amp` 쪽이 사용 중단 경고를 낸다.

    어느 쪽이 있는지 확인해서 쓴다. 학습 환경의 torch 버전을 가정하지 않는다.
    """
    if hasattr(torch.amp, "GradScaler"):
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=enabled)
            scaler_api = "torch.amp.GradScaler"
        except TypeError:
            scaler = torch.amp.GradScaler(enabled=enabled)
            scaler_api = "torch.amp.GradScaler (device 인자 없음)"
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=enabled)
        scaler_api = "torch.cuda.amp.GradScaler"

    if hasattr(torch.amp, "autocast"):
        def autocast():
            return torch.amp.autocast("cuda", enabled=enabled)
        autocast_api = "torch.amp.autocast"
    else:
        def autocast():
            return torch.cuda.amp.autocast(enabled=enabled)
        autocast_api = "torch.cuda.amp.autocast"

    print(f"[환경] AMP {'켜짐' if enabled else '꺼짐'} | "
          f"{scaler_api} + {autocast_api}")
    return scaler, autocast


def main():
    parser = argparse.ArgumentParser()
    # 노트북 TRAIN_CFG와 같은 값이 기본값이다
    parser.add_argument("--backbone", type=str, default="resnet18",
                        choices=sorted(BACKBONES))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", type=str, default="true")
    parser.add_argument("--evaluate-test", type=str, default="true")
    parser.add_argument("--smoke", type=str, default="false")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--checkpoint-rule", type=str, default="best_val",
                        choices=["best_val", "last"],
                        help="best_val: val Macro-F1 최고 epoch (STEP 5). last: 마지막 epoch (STEP 6b~7b)")
    # 분할을 가로지르는 완전 중복 검사. 5856장에 수 초 걸린다.
    parser.add_argument("--duplicate-scan", type=str, default="true")

    parser.add_argument("--dataset-dir",
                        default=os.environ.get("SM_CHANNEL_DATASET", "input/dataset"))
    parser.add_argument("--weights-dir",
                        default=os.environ.get("SM_CHANNEL_WEIGHTS", "input/weights"))
    parser.add_argument("--model-dir",
                        default=os.environ.get("SM_MODEL_DIR", "output/model"))
    parser.add_argument("--output-dir",
                        default=os.environ.get("SM_OUTPUT_DATA_DIR", "output/data"))
    args = parser.parse_args()

    use_amp = parse_bool(args.amp)
    smoke = parse_bool(args.smoke)
    want_test = parse_bool(args.evaluate_test)
    scan_duplicates = parse_bool(args.duplicate_scan)
    experiment_id = resolve_experiment_id(args)
    print(f"[실험] experiment_id={experiment_id}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[환경] device={device} torch={torch.__version__} "
          f"numpy={np.__version__}")
    if device.type == "cuda":
        print(f"[환경] GPU={torch.cuda.get_device_name(0)}")
    else:
        use_amp = False
        print("[환경] GPU가 없다. AMP를 끈다 (로컬 점검용 실행)")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- 데이터 ----------------
    bundle_root = unpack_dataset(args.dataset_dir, Path("/tmp/medi_mercy_bundle"))
    config = json.loads(
        (bundle_root / "preprocess_config.json").read_text(encoding="utf-8")
    )
    mean = config["runtime"]["imagenet_mean"]
    std = config["runtime"]["imagenet_std"]
    print(f"[데이터] 산출물 {bundle_root}")
    print(f"[데이터] 구워진 전처리 "
          f"{[s['name'] for s in config['baked']['steps']]} / "
          f"입력 {config['input_size']}px")
    print(f"[데이터] 런타임 전처리 {[s['name'] for s in config['runtime']['steps']]}")

    product_check = smoke_test_product_dataloader(bundle_root)

    frames = {}
    for split in ("train", "val", "test"):
        frame = pd.read_csv(bundle_root / "manifests" / f"{split}.csv")
        unexpected = set(frame["label"]) - set(GUIDE_CLASSES)
        if unexpected:
            raise ValueError(f"{split}에 모르는 라벨: {unexpected}")
        frames[split] = frame

    # 분할이 섞이지 않았는지 학습 직전에 다시 확인한다. 믿지 않고 검사한다.
    # 표본을 줄이기 전, 전체 매니페스트로 본다.
    split_integrity = audit_split_integrity(
        frames, bundle_root, scan_duplicates=scan_duplicates
    )

    if smoke:
        for split, take in (("train", 240), ("val", 120), ("test", 120)):
            frames[split] = frames[split].sample(
                min(take, len(frames[split])), random_state=0
            ).reset_index(drop=True)
        args.epochs = 2
        print("[점검 모드] 표본을 줄이고 2 epoch만 돈다. 성능 숫자는 의미 없다.")

    counts = frames["train"]["label"].value_counts().reindex(
        GUIDE_CLASSES, fill_value=0
    )
    if (counts == 0).any():
        raise ValueError(f"train에 표본이 없는 클래스가 있다:\n{counts}")
    print("[데이터] " + " / ".join(
        f"{split} {len(frame)}장" for split, frame in frames.items()
    ))

    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        BakedDataset(frames["train"], bundle_root, mean, std),
        shuffle=True, drop_last=True, **loader_args
    )
    # val/test는 섞지 않는다. 환자 단위 집계가 매니페스트 순서에 의존한다.
    val_loader = DataLoader(
        BakedDataset(frames["val"], bundle_root, mean, std),
        shuffle=False, **loader_args
    )
    val_patient_list = frames["val"]["patient"].tolist()

    # ---------------- 모델 ----------------
    # 가이드의 기준 모델은 resnet18이다. 명령행으로 받아 기록에 남긴다 —
    # 코드에 박아두면 SageMaker 콘솔에서 어떤 구조로 학습했는지 확인할 수 없다.
    if args.backbone not in BACKBONES:
        raise ValueError(
            f"지원하지 않는 backbone: {args.backbone}. "
            f"가능한 값 {sorted(BACKBONES)}"
        )
    builder, head_attribute = BACKBONES[args.backbone]

    # 가중치 파일은 backbone 이름으로 찾는다. 아무 .pth나 집으면 구조가
    # 안 맞는 가중치를 조용히 무시하고 학습해 버릴 수 있다.
    expected_weights = f"{args.backbone}_imagenet.pth"
    candidates = sorted(Path(args.weights_dir).rglob(expected_weights))
    if not candidates:
        available = [p.name for p in Path(args.weights_dir).rglob("*.pth")]
        raise FileNotFoundError(
            f"weights 채널에 {expected_weights}가 없다 (있는 파일: {available}). "
            "컨테이너에는 인터넷이 없으므로 사전학습 가중치를 채널로 받아야 한다"
        )

    model = builder(weights=None)
    state = torch.load(candidates[0], map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    # 둘 중 하나라도 비어 있지 않으면 가중치와 구조가 어긋난 것이다.
    # 그대로 두면 사전학습 효과 없이 학습하면서도 오류가 안 난다.
    if missing or unexpected:
        raise RuntimeError(
            f"{args.backbone} 구조와 {candidates[0].name}가 맞지 않는다 "
            f"(미적용 {len(missing)}개, 모르는 키 {len(unexpected)}개). "
            f"예: missing={missing[:3]} unexpected={unexpected[:3]}"
        )

    head = getattr(model, head_attribute)
    setattr(model, head_attribute,
            nn.Linear(head.in_features, len(GUIDE_CLASSES)))
    model = model.to(device)
    total_parameters = sum(p.numel() for p in model.parameters())
    print(f"[모델] {args.backbone} | ImageNet 가중치 {candidates[0].name} 완전 일치 "
          f"| 출력층 {head.out_features} -> {len(GUIDE_CLASSES)}개 클래스 "
          f"| 파라미터 {total_parameters / 1e6:.1f}M")

    head_parameters = list(getattr(model, head_attribute).parameters())
    head_ids = {id(p) for p in head_parameters}
    backbone_parameters = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_parameters, "lr": args.lr_backbone},
         {"params": head_parameters, "lr": args.lr_head}],
        weight_decay=args.weight_decay,
    )

    # 역빈도의 거듭제곱. power=0.5는 노트북 실험과 같다.
    raw_weights = len(frames["train"]) / (len(GUIDE_CLASSES) * counts)
    class_weight = raw_weights ** args.class_weight_power
    class_weight = class_weight / class_weight.mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weight.values, dtype=torch.float32, device=device),
        label_smoothing=args.label_smoothing,
    )
    print("[모델] 클래스 가중치 " + " / ".join(
        f"{SHORT[n]} {class_weight[n]:.3f}" for n in GUIDE_CLASSES
    ))

    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    def lr_scale(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    scaler, autocast = build_amp_tools(use_amp)

    # ---------------- 학습 ----------------
    # 조기 종료를 쓰지 않는다. 코사인 스케줄이 epochs에 맞춰 LR을 0까지
    # 내리도록 짜여 있어서, 중간에 끊으면 수렴 전 모델에서 best를 고르게 된다.
    history = []
    best_f1, best_epoch = -1.0, -1
    checkpoint_path = model_dir / "best_model.pth"
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.time()
        running_loss, seen = 0.0, 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                loss = criterion(model(images), targets)
            scaler.scale(loss).backward()
            if args.grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item() * targets.size(0)
            seen += targets.size(0)

        metrics = evaluate(model, val_loader, criterion, device,
                           patients=val_patient_list)
        epoch_seconds = time.time() - epoch_started
        # 아래 print는 SageMaker 콘솔의 지표 그래프가 읽는 형식이다.
        # metric_definitions 정규식: val_macro_f1=([0-9.]+) 등
        print(f"epoch={epoch};train_loss={running_loss / max(1, seen):.4f};"
              f"val_loss={metrics['loss']:.4f};"
              f"val_macro_f1={metrics['image_macro_f1']:.4f};"
              f"val_macro_auroc={metrics['macro_auroc']:.4f};"
              f"val_balanced_accuracy={metrics['balanced_accuracy']:.4f};"
              f"val_patient_macro_f1={metrics['patient_macro_f1']:.4f};"
              f"epoch_seconds={epoch_seconds:.1f}", flush=True)
        print("  recall " + " ".join(
            f"{k}={v:.3f}" for k, v in metrics["per_class_recall"].items()
        ) + " | auroc " + " ".join(
            f"{k}={v:.3f}" for k, v in metrics["per_class_auroc"].items()
        ), flush=True)
        history.append({
            "epoch": epoch,
            "train_loss": running_loss / max(1, seen),
            "val_loss": metrics["loss"],
            "val_macro_f1": metrics["image_macro_f1"],
            "val_macro_auroc": metrics["macro_auroc"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_accuracy": metrics["accuracy"],
            "val_patient_macro_f1": metrics["patient_macro_f1"],
            "epoch_seconds": epoch_seconds,
            "elapsed_seconds": time.time() - started,
            **{f"val_auroc_{k}": v
               for k, v in metrics["per_class_auroc"].items()},
            **{f"val_recall_{k}": v
               for k, v in metrics["per_class_recall"].items()},
        })
        # 동률이면 더 이른 에폭을 유지한다 (TIE_BREAK_RULE).
        # --checkpoint-rule last: 마지막 epoch를 쓴다 (STEP 6b~7b와 같은 규칙. val로 고르지 않는다)
        if args.checkpoint_rule == "last":
            if epoch == args.epochs:
                best_f1, best_epoch = metrics["image_macro_f1"], epoch
                torch.save(model.state_dict(), checkpoint_path)
        elif metrics["image_macro_f1"] > best_f1:
            best_f1 = metrics["image_macro_f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)

    elapsed = time.time() - started
    print(f"[학습] 완료 {elapsed / 60:.1f}분 | best epoch {best_epoch}/{args.epochs} "
          f"| val Macro-F1 {best_f1:.4f}")

    # ---------------- 최종 평가 ----------------
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    val_final = evaluate(model, val_loader, criterion, device,
                         patients=val_patient_list)

    record = {
        "experiment_id": experiment_id,
        "task": "CXR 폐렴 3분류",
        "classes": GUIDE_CLASSES,
        "class_display": GUIDE_DISPLAY,
        "class_index_note": (
            "가이드 표의 번호 순서를 따른다 (0 NORMAL / 1 BACTERIAL / 2 VIRAL). "
            "노트북 실험은 알파벳 순을 썼으므로 체크포인트 간 출력층 순서가 다르다"
        ),
        "trained_on": "medi_mercy_output.zip (STEP 4 제품 산출물)",
        "product_dataloader_check": product_check,
        "split_integrity": split_integrity,
        "baked_preprocessing": config["baked"]["steps"],
        "runtime_preprocessing": config["runtime"]["steps"],
        "input_size": config["input_size"],
        "architecture": args.backbone,
        "architecture_note": (
            f"가이드 기준 모델: ImageNet 사전학습 {args.backbone}의 출력층을 "
            f"{len(GUIDE_CLASSES)}개 클래스로 변경"
        ),
        "total_parameters": total_parameters,
        "pretrained_weights": candidates[0].name,
        "selection_rule": TIE_BREAK_RULE,
        "hyperparameters": {
            "backbone": args.backbone,
            "epochs": args.epochs, "batch_size": args.batch_size,
            "lr_backbone": args.lr_backbone, "lr_head": args.lr_head,
            "weight_decay": args.weight_decay,
            "warmup_epochs": args.warmup_epochs,
            "label_smoothing": args.label_smoothing,
            "class_weight_power": args.class_weight_power,
            "grad_clip": args.grad_clip, "seed": args.seed, "amp": use_amp,
            "early_stopping": False,
        },
        "class_weights": {n: float(class_weight[n]) for n in GUIDE_CLASSES},
        "images": {k: len(v) for k, v in frames.items()},
        # 누수 검사는 전체 매니페스트로 했지만, 여기 기록하는 환자 수는
        # 실제로 학습/평가에 쓴 표본 기준이다 (점검 모드에서 달라진다)
        "patients": {k: int(v["patient"].nunique()) for k, v in frames.items()},
        "best_epoch": best_epoch,
        "val_image_macro_f1": val_final["image_macro_f1"],
        "val_patient_macro_f1": val_final["patient_macro_f1"],
        "val_accuracy": val_final["accuracy"],
        "val_balanced_accuracy": val_final["balanced_accuracy"],
        "val_macro_auroc": val_final["macro_auroc"],
        "val_per_class_auroc": val_final["per_class_auroc"],
        "val_per_class_recall": val_final["per_class_recall"],
        "val_per_class_f1": val_final["per_class_f1"],
        "val_confusion_matrix": val_final["confusion_matrix"],
        "elapsed_seconds": elapsed,
        "smoke": smoke,
        "environment": {"torch": torch.__version__, "numpy": np.__version__,
                        "pandas": pd.__version__, "device": str(device)},
    }

    evaluations = {"val": val_final}
    patient_counts = {"val": int(frames["val"]["patient"].nunique())}

    if want_test:
        # 사전 약속: 설정은 이미 동결됐고, 여기서 나온 숫자를 보고 바꾸지 않는다.
        print("\n[test] 동결된 설정으로 1회 평가한다. 선택에 쓰지 않는다.")
        test_loader = DataLoader(
            BakedDataset(frames["test"], bundle_root, mean, std),
            shuffle=False, **loader_args
        )
        test_metrics = evaluate(model, test_loader, criterion, device,
                                patients=frames["test"]["patient"].tolist())
        evaluations["test"] = test_metrics
        patient_counts["test"] = int(frames["test"]["patient"].nunique())
        record.update({
            "test_image_macro_f1": test_metrics["image_macro_f1"],
            "test_patient_macro_f1": test_metrics["patient_macro_f1"],
            "test_accuracy": test_metrics["accuracy"],
            "test_balanced_accuracy": test_metrics["balanced_accuracy"],
            "test_macro_auroc": test_metrics["macro_auroc"],
            "test_per_class_auroc": test_metrics["per_class_auroc"],
            "test_per_class_recall": test_metrics["per_class_recall"],
            "test_per_class_f1": test_metrics["per_class_f1"],
            "test_confusion_matrix": test_metrics["confusion_matrix"],
        })
        print(f"test_macro_f1={test_metrics['image_macro_f1']:.4f};"
              f"test_macro_auroc={test_metrics['macro_auroc']:.4f};"
              f"test_balanced_accuracy={test_metrics['balanced_accuracy']:.4f};"
              f"test_patient_macro_f1={test_metrics['patient_macro_f1']:.4f}",
              flush=True)
        print("  recall " + " ".join(
            f"{k}={v:.3f}" for k, v in test_metrics["per_class_recall"].items()
        ))
        print("  auroc  " + " ".join(
            f"{k}={v:.3f}" for k, v in test_metrics["per_class_auroc"].items()
        ))
        print("  혼동 행렬 (행=정답, 열=예측), 클래스 순서 "
              f"{[SHORT[n] for n in GUIDE_CLASSES]}")
        for row in test_metrics["confusion_matrix"]:
            print(f"    {row}")

        # 가이드 열 이름(relative_path, group, true_label, p_normal ...)으로 쓴다.
        # prob_NORM 계열 기존 열도 함께 남는다.
        predictions = write_guide_test_predictions(
            output_dir / "test_predictions.csv", frames["test"], test_metrics
        )
        print(f"  예측 CSV {len(predictions)}행 저장 "
              f"({len(predictions.columns)}개 열)")

    # ---------------- 저장 ----------------
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    (model_dir / "class_names.json").write_text(
        json.dumps({"classes": GUIDE_CLASSES, "display": GUIDE_DISPLAY,
                    "index_order": "가이드 표 기준"},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # Endpoint가 전처리를 재현할 수 있도록 사양을 모델과 함께 둔다
    shutil.copy(bundle_root / "preprocess_config.json",
                model_dir / "preprocess_config.json")
    # 가이드 §7이 이름으로 요구하는 파일
    write_metadata_json(model_dir / "metadata.json", config,
                        args.backbone, config["input_size"])

    for target in (model_dir, output_dir):
        (target / "metrics.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_metrics_csv(target / "metrics.csv", evaluations,
                          experiment_id=experiment_id,
                          patient_counts=patient_counts)
        write_experiment_summary(target / "experiment_summary.json", record,
                                 manifest_dir=bundle_root / "manifests")

    print(f"\n[저장] {model_dir}: best_model.pth, class_names.json, "
          "preprocess_config.json, metadata.json, metrics.json, metrics.csv, "
          "experiment_summary.json")
    print(f"[저장] {output_dir}: history.csv, metrics.json, metrics.csv, "
          "experiment_summary.json"
          + (", test_predictions.csv" if want_test else ""))
    print(f"\n최종 val Macro-F1 {val_final['image_macro_f1']:.4f} "
          f"/ 환자 {val_final['patient_macro_f1']:.4f} "
          f"/ Macro AUROC {val_final['macro_auroc']:.4f}")

    across = (split_integrity.get("duplicate_scan") or {})
    if isinstance(across, dict) and across.get("duplicate_across_split"):
        print(f"\n[주의] 분할 간 완전 중복 "
              f"{across['duplicate_across_split']}건이 있다. 위 test 숫자는 "
              f"그만큼 과대평가다. 보고서에 명시해야 한다.")


if __name__ == "__main__":
    main()
