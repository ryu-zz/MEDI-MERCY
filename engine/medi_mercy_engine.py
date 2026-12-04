"""MEDI-MERCY 엔진 — 흉부 X-ray 데이터셋 zip을 받아 전처리를 진단하고 추천한다.

SageMaker Training Job에서 실행한다 (GPU, 인터넷 없음). 로컬 점검도 같은 파일로 한다.

단계
    [1] 데이터 점검   파일 구조·라벨·손상·완전 중복·환자 키·클래스 분포
    [2] 분할          환자 단위 train / val / test (test가 있으면 그대로), 누수 0건 확인
    [3] 지름길 진단   촬영 구도(종횡비, 폐가 사진에서 차지하는 비중)만으로 라벨이 갈리는가
    [4] 후보 비교     같은 ResNet18, 같은 설정, 입력만 바꿔 학습 (마지막 epoch, val로 고르지 않음)
    [5] 차단 시험     폐는 자르지 않고 위아래 여백만 줄였을 때 판정이 뒤집히는가
    [6] 추천          규칙으로 1개 선택 -> decision.json 동결 -> test는 그 뒤에 1회 (참고)
    [7] 산출물        추천 전처리를 적용한 데이터 zip, report.json, report.html

추천 규칙 (STEP 6b~7b에서 얻은 교훈을 코드로 옮겼다)
    - 같은 분포의 val 점수는 지름길을 보상한다. 지름길이 발견되고 차단 시험에 정보가 있으면
      차단을 통과한 후보만 추천 대상이 된다
    - 지름길이 없으면 모든 후보가 대상이다
    - 대상 중 val Macro-F1 최고와 허용 폭(시드 잡음) 이내인 후보가 여럿이면 단계가 가장 적은 후보

입력 zip 형식
    A. 폴더 구조   [train|val|test/]<클래스>/<이미지>   (split 폴더가 없으면 엔진이 나눈다)
                   Kermany(NORMAL/PNEUMONIA + 파일명 bacteria/virus)는 3분류로 자동 변환
    B. labels.csv  열: path(또는 filename), label, [patient], [split]
"""
import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ptsemseg.pspnet import pspnet  # noqa: E402

ENGINE_VERSION = "1.0.0"
IMAGE_EXT = {".jpeg", ".jpg", ".png"}
Image.MAX_IMAGE_PIXELS = 60_000_000

# ---- 후보 전처리. 마스킹·뼈 제거는 STEP 7에서 해롭거나 이득이 없어 넣지 않는다 ----
CANDIDATES = OrderedDict([
    ("baseline", {"steps": [], "label": "원본 → 정사각형 (기준선)"}),
    ("clahe", {"steps": ["clahe"], "label": "CLAHE 대비 보정"}),
    ("gamma", {"steps": ["gamma"], "label": "감마 1.4"}),
    ("lung_crop", {"steps": ["crop"], "label": "폐 크롭"}),
    ("lung_crop_clahe", {"steps": ["crop", "clahe"], "label": "폐 크롭 + CLAHE"}),
])
EXCLUDED = {
    "lung_mask": "폐렴으로 하얘진 부위를 분할 모델이 폐 밖으로 보고 지운다 (Kermany test −0.024)",
    "bone_suppression": "폐 크롭에 더하는 이득이 없고(−0.005) 뼈 성분 크기가 새 단서가 된다",
    "augmentation": "증강 강도가 올라갈수록 성능이 떨어졌다 (Kermany 15종 비교)",
}
TRAIN_CFG = {"batch_size": 32, "lr_backbone": 1e-4, "lr_head": 1e-3, "weight_decay": 1e-4, "warmup_epochs": 1,
             "label_smoothing": 0.05, "class_weight_power": 0.5, "grad_clip": 1.0, "checkpoint": "last_epoch"}
MODES = {"fast": {"epochs": 10, "seeds": [42], "blocking_images": 400},
         "full": {"epochs": 15, "seeds": [42, 43], "blocking_images": None}}
CACHE_SIZE, INPUT_SIZE, JPEG_QUALITY = 256, 224, 95
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SEG_SIZE, SEG_THRESHOLD, MIN_LUNG_AREA, MIN_SINGLE_LUNG = 512, 0.5, 0.05, 0.01
SEG_TARGETS = 14
LUNG_IDX = [4, 5]
CLAHE_CLIP, CLAHE_TILE, GAMMA = 2.0, 8, 1.4
SHORTCUT_SEPARABILITY = 0.70      # 구도 정보만으로 이 정도로 갈리면 지름길 의심
BLOCK_TARGET = 0.92               # 폐가 세로의 92%를 차지하도록 위아래 여백만 줄인다
INFORMATIVE_FLIP = 0.10           # 기준선의 판정이 이만큼 이상 뒤집혀야 정보가 있는 시험
BLOCKING_RATIO = 0.5
DEFAULT_TOLERANCE = 0.0085        # Kermany에서 측정한 시드 잡음 (시드 1개일 때 사용)
VAL_FRACTION, TEST_FRACTION = 0.2, 0.15


def log(stage, message):
    print(f"[{stage}] {message}", flush=True)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# =====================================================================================
# 지표 (sklearn 없이)
# =====================================================================================
def macro_f1(y, pred, k):
    m = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(m).astype(float)
    d = 2 * tp + (m.sum(0) - tp) + (m.sum(1) - tp)
    return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)))


def auc(binary, score):
    binary = np.asarray(binary).astype(bool)
    pos, neg = binary.sum(), (~binary).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[binary].sum() - pos * (pos + 1) / 2) / (pos * neg))


def separability(labels, values, classes):
    """클래스 하나 대 나머지 AUC의 최댓값을 분리도로 쓴다 (0.5 = 정보 없음)."""
    best, which = 0.5, None
    for c in classes:
        a = auc(labels == c, values)
        if not math.isnan(a) and max(a, 1 - a) > best:
            best, which = max(a, 1 - a), c
    return round(float(best), 3), which


# =====================================================================================
# [1] 데이터 점검
# =====================================================================================
def safe_extract(zip_path, target):
    target.mkdir(parents=True, exist_ok=True)
    base = target.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for item in archive.infolist():
            resolved = (target / item.filename).resolve()
            if resolved != base and base not in resolved.parents:
                raise RuntimeError(f"안전하지 않은 zip 경로: {item.filename}")
        archive.extractall(target)


def visible(path):
    return not any(part.startswith(".") or part == "__MACOSX" for part in path.parts)


KERMANY_PERSON = re.compile(r"person(\d+)_", re.I)
KERMANY_IM = re.compile(r"IM-(\d+)", re.I)


def discover(root):
    """zip 안의 이미지를 찾아 표준 표(path, label, patient, split)로 만든다."""
    csvs = [p for p in root.rglob("labels.csv") if visible(p.relative_to(root))]
    if csvs:
        base = csvs[0].parent
        table = pd.read_csv(csvs[0])
        table.columns = [c.strip().lower() for c in table.columns]
        path_col = "path" if "path" in table else "filename"
        if path_col not in table or "label" not in table:
            raise ValueError("labels.csv에는 path(또는 filename)와 label 열이 있어야 한다")
        frame = pd.DataFrame({"path": [str((base / p).relative_to(root)) for p in table[path_col]],
                              "label": table["label"].astype(str).str.strip()})
        frame["patient"] = table["patient"].astype(str) if "patient" in table else None
        frame["split"] = table["split"].astype(str).str.lower() if "split" in table else None
        return frame, "labels_csv"

    rows = []
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if p.is_file() and p.suffix.lower() in IMAGE_EXT and visible(rel) and len(rel.parts) >= 2:
            split = next((s.lower() for s in rel.parts[:-1] if s.lower() in ("train", "val", "test")), None)
            rows.append({"path": str(rel), "label": rel.parts[-2], "patient": None, "split": split})
    if not rows:
        raise ValueError("이미지를 찾지 못했다. [split/]클래스/이미지 구조 또는 labels.csv가 필요하다")
    frame = pd.DataFrame(rows)

    # ---- Kermany 규칙: PNEUMONIA를 파일명 토큰으로 세균성/바이러스성으로 나누고 환자 키를 만든다 ----
    labels = set(frame["label"].str.upper())
    names = frame["path"].map(lambda s: Path(s).name.lower())
    if labels == {"NORMAL", "PNEUMONIA"} and names.str.contains("bacteria|virus").mean() > 0.3:
        def kermany(row):
            name = Path(row["path"]).name
            scope = "test" if row["split"] == "test" else "dev"
            if row["label"].upper() == "NORMAL":
                m = KERMANY_IM.search(name)
                return "NORMAL", f"{scope}::im::{m.group(1) if m else name}"
            label = "BACTERIAL_PNEUMONIA" if "bacteria" in name.lower() else (
                "VIRAL_PNEUMONIA" if "virus" in name.lower() else "PNEUMONIA")
            m = KERMANY_PERSON.search(name)
            return label, f"{scope}::p::{label}::{m.group(1) if m else name}"
        mapped = frame.apply(kermany, axis=1, result_type="expand")
        frame["label"], frame["patient"] = mapped[0], mapped[1]
        return frame, "folder_kermany"
    return frame, "folder"


GUIDE_ORDER = ["NORMAL", "BACTERIAL_PNEUMONIA", "VIRAL_PNEUMONIA"]


def class_order(labels):
    """가이드 3분류면 가이드 순서(정상/세균/바이러스), 아니면 정상을 앞에 두고 이름순."""
    labels = list(labels)
    if set(labels) == set(GUIDE_ORDER):
        return list(GUIDE_ORDER)
    return sorted(labels, key=lambda c: (c.upper() != "NORMAL", c))


def inspect_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height, mode = image.width, image.height, image.mode
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return {"ok": True, "width": width, "height": height, "mode": mode, "sha256": digest,
                "bytes": path.stat().st_size}
    except Exception as error:                              # noqa: BLE001
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}


def audit(root, max_images=None, seed=42):
    frame, adapter = discover(root)
    if max_images and len(frame) > max_images:
        frame = (frame.groupby("label", group_keys=False)
                 .apply(lambda g: g.sample(min(len(g), max(2, max_images // frame["label"].nunique())), random_state=seed))
                 .reset_index(drop=True))
    with ThreadPoolExecutor(max_workers=16) as pool:
        info = list(pool.map(lambda p: inspect_image(root / p), frame["path"]))
    frame = pd.concat([frame.reset_index(drop=True), pd.DataFrame(info)], axis=1)
    if "error" not in frame:
        frame["error"] = None
    broken = frame[~frame["ok"]]
    frame = frame[frame["ok"]].reset_index(drop=True)
    keyless = frame["patient"].isna().all()
    if keyless:
        frame["patient"] = frame["path"].map(lambda s: "img::" + Path(s).stem)
    within = frame[frame.duplicated("sha256", keep=False)]
    report = {
        "adapter": adapter,
        "images_found": int(len(frame) + len(broken)),
        "images_usable": int(len(frame)),
        "broken": broken[["path", "error"]].head(20).to_dict(orient="records"),
        "broken_count": int(len(broken)),
        "classes": class_order(frame["label"].unique().tolist()),
        "class_counts": frame["label"].value_counts().sort_index().to_dict(),
        "original_splits": {k: int(v) for k, v in frame["split"].fillna("(없음)").value_counts().items()},
        "patient_key": "없음 — 사진마다 환자 1명으로 본다 (누수를 막을 수 없다)" if keyless else
        ("Kermany 파일명 규칙 (personN / IM-####)" if adapter == "folder_kermany" else "labels.csv patient 열"),
        "patients": int(frame["patient"].nunique()),
        "exact_duplicate_groups": int(within["sha256"].nunique()),
        "size_median": [int(frame["width"].median()), int(frame["height"].median())],
        "modes": frame["mode"].value_counts().to_dict(),
    }
    if len(report["classes"]) < 2:
        raise ValueError("클래스가 2개 이상이어야 한다")
    return frame, report


# =====================================================================================
# [2] 분할
# =====================================================================================
def group_split(frame, fraction, seed):
    """환자 그룹을 쪼개지 않고, 클래스마다 목표 비율에 가깝게 떼어낸다."""
    rng = random.Random(seed)
    groups = [(p, g) for p, g in frame.groupby("patient")]
    rng.shuffle(groups)
    target = frame["label"].value_counts() * fraction
    taken, chosen = Counter(), set()
    for patient, g in groups:
        label = g["label"].mode().iloc[0]
        if taken[label] + len(g) <= target[label] * 1.05:
            chosen.add(patient)
            taken[label] += len(g)
    mask = frame["patient"].isin(chosen)
    return frame[~mask].reset_index(drop=True), frame[mask].reset_index(drop=True)


def make_splits(frame, seed):
    notes = []
    has_test = (frame["split"] == "test").any()
    if has_test:
        test = frame[frame["split"] == "test"].reset_index(drop=True)
        dev = frame[frame["split"] != "test"].reset_index(drop=True)
        notes.append("원본 test를 그대로 test로 쓴다 (다른 분포일 수 있어 더 엄격한 시험이다)")
    else:
        dev, test = group_split(frame, TEST_FRACTION, seed + 1)
        notes.append(f"test가 없어 환자 단위로 {TEST_FRACTION:.0%}를 떼어 test로 만들었다 (같은 분포라 지름길을 못 잡을 수 있다)")
    val_orig = dev[dev["split"] == "val"]
    per_class = val_orig["label"].value_counts().reindex(sorted(frame["label"].unique()), fill_value=0)
    if len(val_orig) and per_class.min() >= 30:
        train, val = dev[dev["split"] != "val"].reset_index(drop=True), val_orig.reset_index(drop=True)
        notes.append("원본 val을 그대로 쓴다")
    else:
        train, val = group_split(dev, VAL_FRACTION, seed)
        if len(val_orig):
            notes.append(f"원본 val이 작거나(클래스 최소 {int(per_class.min())}장) 클래스가 비어 train과 합친 뒤 환자 단위로 다시 나눴다")
        else:
            notes.append(f"val이 없어 환자 단위로 {VAL_FRACTION:.0%}를 떼어 만들었다")

    # ---- 분할을 가로지르는 완전 중복은 test 쪽을 남기고 train/val에서 뺀다 ----
    test_hashes = set(test["sha256"])
    cross = int(train["sha256"].isin(test_hashes).sum() + val["sha256"].isin(test_hashes).sum())
    train = train[~train["sha256"].isin(test_hashes)]
    val = val[~val["sha256"].isin(test_hashes)]
    cross_tv = int(train["sha256"].isin(set(val["sha256"])).sum())
    train = train[~train["sha256"].isin(set(val["sha256"]))].reset_index(drop=True)
    val = val.reset_index(drop=True)
    splits = {"train": train, "val": val, "test": test}
    leaks = {"train-val": len(set(train["patient"]) & set(val["patient"])),
             "dev-test": len((set(train["patient"]) | set(val["patient"])) & set(test["patient"]))}
    if any(leaks.values()):
        raise RuntimeError(f"환자 누수: {leaks}")
    report = {
        "notes": notes,
        "counts": {k: v["label"].value_counts().sort_index().to_dict() for k, v in splits.items()},
        "images": {k: int(len(v)) for k, v in splits.items()},
        "patient_leaks": leaks,
        "cross_split_exact_duplicates_removed": cross + cross_tv,
        "prior_shift_pp": {c: round(100 * ((test["label"] == c).mean() - (pd.concat([train, val])["label"] == c).mean()), 1)
                           for c in sorted(frame["label"].unique())},
    }
    return splits, report


# =====================================================================================
# 폐 분할 (TorchXRayVision ChestX-Det PSPNet과 같은 네트워크·가중치)
# =====================================================================================
class LungSegmenter(nn.Module):
    def __init__(self, weight_path, device):
        super().__init__()
        self.model = pspnet(SEG_TARGETS)
        state = torch.load(weight_path, map_location="cpu")
        self.model.load_state_dict(OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in state.items()))
        self.model.eval().to(device)
        self.device = device
        self.norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    @torch.no_grad()
    def boxes(self, grays):
        x = torch.cat([F.interpolate(torch.from_numpy(((2 * (g / 255.0) - 1.0) * 1024).astype(np.float32))[None, None],
                                     size=(SEG_SIZE, SEG_SIZE), mode="bilinear", align_corners=False) for g in grays])
        x = ((x.repeat(1, 3, 1, 1) + 1024) / 2048).to(self.device)
        p = torch.sigmoid(self.model(self.norm(x)))[:, LUNG_IDX].float().cpu().numpy()
        out = []
        for gray, prob in zip(grays, p):
            h, w = gray.shape
            left, right = prob[0] > SEG_THRESHOLD, prob[1] > SEG_THRESHOLD
            union = left | right
            rec = {"width": w, "height": h, "lung_area": float(union.mean()),
                   "ok": bool(union.mean() >= MIN_LUNG_AREA and min(left.mean(), right.mean()) >= MIN_SINGLE_LUNG)}
            if union.any():
                ys, xs = np.nonzero(union)
                rec.update(x0=xs.min() / SEG_SIZE * w, x1=(xs.max() + 1) / SEG_SIZE * w,
                           y0=ys.min() / SEG_SIZE * h, y1=(ys.max() + 1) / SEG_SIZE * h)
            else:
                rec.update(x0=0.0, x1=float(w), y0=0.0, y1=float(h))
            out.append(rec)
        return out


def load_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def crop_box(rec):
    w, h = int(rec["width"]), int(rec["height"])
    if not rec["ok"]:
        return (0, 0, w, h)
    return (max(0, int(math.floor(rec["x0"]))), max(0, int(math.floor(rec["y0"]))),
            min(w, int(math.ceil(rec["x1"]))), min(h, int(math.ceil(rec["y1"]))))


def segment_all(paths, root, segmenter, batch=16):
    records, started = {}, time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            for p, rec in zip(chunk, segmenter.boxes(list(pool.map(lambda q: load_gray(root / q), chunk)))):
                records[p] = rec
            if (i // batch) % 40 == 0:
                log("3/7 진단", f"폐 분할 {min(i + batch, len(paths))}/{len(paths)} ({(i + batch) / max(1e-6, time.time() - started):.1f}장/초)")
    return records


# =====================================================================================
# [3] 지름길 진단
# =====================================================================================
def diagnose(splits, boxes, classes):
    dev = pd.concat([splits["train"], splits["val"]]).reset_index(drop=True)
    test = splits["test"]

    def features(frame):
        f = pd.DataFrame({"label": frame["label"].values, "aspect": frame["width"] / frame["height"]})
        recs = [boxes[p] for p in frame["path"]]
        f["lung_found"] = [r["ok"] for r in recs]
        f["lung_share_height"] = [(r["y1"] - r["y0"]) / r["height"] for r in recs]
        f["lung_share_width"] = [(r["x1"] - r["x0"]) / r["width"] for r in recs]
        f["crop_aspect"] = [((c[2] - c[0]) / max(1, c[3] - c[1])) for c in map(crop_box, recs)]
        return f

    fd, ft = features(dev), features(test)
    ok = fd[fd["lung_found"]]
    labels = ok["label"].to_numpy()
    frame_cues = {}
    for col, meaning in (("aspect", "원본 종횡비 — 원본을 그대로 쓰면 찌그러짐으로 남는다"),
                         ("lung_share_height", "폐 세로 비중 — 위아래 여백을 얼마나 두고 찍었나"),
                         ("lung_share_width", "폐 가로 비중 — 좌우 여백")):
        sep, cls = separability(labels, ok[col].to_numpy(), classes)
        frame_cues[col] = {"separability": sep, "most_separated_class": cls, "meaning": meaning}
    residual_sep, residual_cls = separability(labels, ok["crop_aspect"].to_numpy(), classes)
    worst = max(frame_cues.items(), key=lambda kv: kv[1]["separability"])
    detected = worst[1]["separability"] >= SHORTCUT_SEPARABILITY
    shift = {}
    for c in classes:
        a, b = fd.loc[fd["label"] == c, "lung_share_height"], ft.loc[ft["label"] == c, "lung_share_height"]
        if len(a) and len(b):
            shift[c] = {"dev": round(float(a.median()), 3), "test": round(float(b.median()), 3)}
    fallback = {c: {"dev": int((~fd.loc[fd["label"] == c, "lung_found"]).sum()),
                    "test": int((~ft.loc[ft["label"] == c, "lung_found"]).sum())} for c in classes}
    return {
        "shortcut_detected": bool(detected),
        "threshold": SHORTCUT_SEPARABILITY,
        "strongest_cue": worst[0],
        "frame_cues_dev": frame_cues,
        "lung_share_height_median": shift,
        "after_crop_residual": {"crop_aspect_separability": residual_sep, "class": residual_cls},
        "lung_not_found": fallback,
        "lung_not_found_rate": round(float((~pd.concat([fd, ft])["lung_found"]).mean()), 4),
        "verdict": (f"촬영 구도({worst[0]})만으로 dev의 라벨이 분리도 {worst[1]['separability']}로 갈린다. "
                    "모델이 폐가 아니라 구도를 배울 위험이 크다" if detected else
                    f"구도 정보의 분리도가 {worst[1]['separability']}로 기준({SHORTCUT_SEPARABILITY}) 미만이다. 뚜렷한 구도 지름길은 없다"),
    }


# =====================================================================================
# [4] 후보 비교
# =====================================================================================
_CLAHE = None


def apply_steps(gray, rec, steps):
    global _CLAHE
    image = np.rint(gray).astype(np.uint8)
    if "crop" in steps:
        x0, y0, x1, y1 = crop_box(rec)
        image = image[y0:y1, x0:x1]
    square = np.asarray(Image.fromarray(image).convert("RGB").resize((CACHE_SIZE, CACHE_SIZE), Image.BICUBIC).convert("L"))
    if "clahe" in steps:
        import cv2
        _CLAHE = _CLAHE or cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILE, CLAHE_TILE))
        square = _CLAHE.apply(np.ascontiguousarray(square))
    if "gamma" in steps:
        square = np.rint(np.power(square / 255.0, GAMMA) * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(square).convert("RGB")


def jpeg(image):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=JPEG_QUALITY)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def bake(all_rows, root, boxes, cache, names):
    def job(row):
        gray = load_gray(root / row["path"])
        for name in names:
            dest = cache / name / f"{row['uid']}.jpg"
            if not dest.exists():
                apply_steps(gray, boxes[row["path"]], CANDIDATES[name]["steps"]).save(dest, "JPEG", quality=JPEG_QUALITY)
    for name in names:
        (cache / name).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(4, (os.cpu_count() or 4) * 2)) as pool:
        list(pool.map(job, all_rows))


EVAL_TF = transforms.Compose([transforms.Resize((INPUT_SIZE, INPUT_SIZE), antialias=True), transforms.ToTensor(),
                              transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class CacheSet(Dataset):
    def __init__(self, frame, folder, class_index):
        self.paths = [folder / f"{u}.jpg" for u in frame["uid"]]
        self.y = [class_index[l] for l in frame["label"]]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            return EVAL_TF(image.convert("RGB")), self.y[i]


def build_resnet(num_classes, weights_path=None):
    model = models.resnet18(weights=None)
    if weights_path:
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return np.concatenate([torch.softmax(model(x.to(device)).float(), 1).cpu().numpy() for x, _ in loader])


def train_one(name, seed, splits, cache, classes, weights_path, epochs, device, workers):
    index = {c: i for i, c in enumerate(classes)}
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    loader = DataLoader(CacheSet(splits["train"], cache / name, index), batch_size=TRAIN_CFG["batch_size"],
                        shuffle=True, drop_last=len(splits["train"]) > TRAIN_CFG["batch_size"],
                        num_workers=workers, pin_memory=device.type == "cuda")
    model = build_resnet(len(classes), weights_path).to(device)
    counts = splits["train"]["label"].value_counts().reindex(classes).fillna(1)
    w = (len(splits["train"]) / (len(classes) * counts)) ** TRAIN_CFG["class_weight_power"]
    criterion = nn.CrossEntropyLoss(weight=torch.tensor((w / w.mean()).values, dtype=torch.float32, device=device),
                                    label_smoothing=TRAIN_CFG["label_smoothing"])
    head = {id(p) for p in model.fc.parameters()}
    optimizer = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in head], "lr": TRAIN_CFG["lr_backbone"]},
                                   {"params": list(model.fc.parameters()), "lr": TRAIN_CFG["lr_head"]}],
                                  weight_decay=TRAIN_CFG["weight_decay"])
    total, warm = epochs * len(loader), TRAIN_CFG["warmup_epochs"] * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / max(1, warm) if s < warm else
                                                  0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    started = time.time()
    for _ in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
    log("4/7 후보", f"{name} seed {seed} 학습 {(time.time() - started) / 60:.1f}분")
    return model.eval()


def loader_for(frame, folder, classes, workers):
    return DataLoader(CacheSet(frame, folder, {c: i for i, c in enumerate(classes)}), batch_size=64,
                      shuffle=False, num_workers=workers)


# =====================================================================================
# [5] 차단 시험
# =====================================================================================
def tighten_rows(rec, target):
    h = int(rec["height"])
    if not rec["ok"]:
        return 0, h
    top_l, bot_l = float(rec["y0"]), float(rec["y1"])
    new_h = (bot_l - top_l) / target
    if new_h >= h:
        return 0, h
    c = (top_l + bot_l) / 2
    top, bottom = c - new_h / 2, c + new_h / 2
    if top < 0:
        bottom, top = bottom - top, 0.0
    if bottom > h:
        top, bottom = top - (bottom - h), float(h)
    return min(max(0, int(round(top))), int(math.floor(top_l))), max(min(h, int(round(bottom))), int(math.ceil(bot_l)))


def blocking_test(models_by, frame, root, boxes, segmenter, classes, device, limit, seed):
    sample = frame if not limit or len(frame) <= limit else (
        frame.groupby("label", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), max(1, int(limit * len(g) / len(frame)))), random_state=seed)))
    sample = sample.reset_index(drop=True)
    originals, tightened, changed = {n: [] for n in models_by}, {n: [] for n in models_by}, 0
    for i in range(0, len(sample), 16):
        chunk = sample.iloc[i:i + 16]
        grays = [load_gray(root / p) for p in chunk["path"]]
        recs = [boxes[p] for p in chunk["path"]]
        cut = []
        for g, r in zip(grays, recs):
            t, b = tighten_rows(r, BLOCK_TARGET)
            changed += int((t, b) != (0, g.shape[0]))
            cut.append(np.ascontiguousarray(g[t:b]))
        new_recs = segmenter.boxes(cut)                      # 실제 서비스처럼 다시 분할한다
        for name in models_by:
            steps = CANDIDATES[name]["steps"]
            originals[name].append(torch.stack([EVAL_TF(jpeg(apply_steps(g, r, steps))) for g, r in zip(grays, recs)]))
            tightened[name].append(torch.stack([EVAL_TF(jpeg(apply_steps(g, r, steps))) for g, r in zip(cut, new_recs)]))
    y = sample["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    result = {}
    for name, seeds in models_by.items():
        a, b = torch.cat(originals[name]), torch.cat(tightened[name])
        flips, drops = [], defaultdict(list)
        for model in seeds:
            with torch.no_grad():
                pa = torch.cat([model(a[j:j + 64].to(device)).argmax(1).cpu() for j in range(0, len(a), 64)]).numpy()
                pb = torch.cat([model(b[j:j + 64].to(device)).argmax(1).cpu() for j in range(0, len(b), 64)]).numpy()
            flips.append(float((pa != pb).mean()))
            for k, c in enumerate(classes):
                m = y == k
                if m.any():
                    drops[c].append(float((pa[m] == k).mean() - (pb[m] == k).mean()))
        result[name] = {"flip_rate": round(float(np.mean(flips)), 4),
                        "own_class_rate_drop": {c: round(float(np.mean(v)), 4) for c, v in drops.items()}}
    return result, {"images": int(len(sample)), "images_actually_reframed": int(changed), "target_lung_share": BLOCK_TARGET}


# =====================================================================================
# [7] 산출물
# =====================================================================================
DATALOADER_PY = '''"""MEDI-MERCY 산출물 데이터 로더. preprocessed/ 이미지에는 추천 전처리와 224px 리사이즈가 적용돼 있다."""
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "preprocess_config.json").read_text(encoding="utf-8"))
CLASSES = CONFIG["classes"]
INDEX = {c: i for i, c in enumerate(CLASSES)}
TF = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize(CONFIG["runtime"]["imagenet_mean"], CONFIG["runtime"]["imagenet_std"])])


class PreprocessedCXRDataset(Dataset):
    def __init__(self, split, transform=TF):
        frame = pd.read_csv(ROOT / "manifests" / (split + ".csv"))
        self.paths = [ROOT / p for p in frame["preprocessed_path"]]
        self.targets = [INDEX[l] for l in frame["label"]]
        self.patients = frame["patient"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            return self.transform(image.convert("RGB")), self.targets[i]


def class_weights(split="train", power=0.5):
    frame = pd.read_csv(ROOT / "manifests" / (split + ".csv"))
    counts = frame["label"].value_counts().reindex(CLASSES)
    w = (len(frame) / (len(CLASSES) * counts)) ** power
    return torch.tensor((w / w.mean()).values, dtype=torch.float32)


def build_loaders(batch_size=32, num_workers=4):
    return {s: DataLoader(PreprocessedCXRDataset(s), batch_size=batch_size, shuffle=s == "train",
                          drop_last=s == "train", num_workers=num_workers) for s in ("train", "val", "test")}, CLASSES


if __name__ == "__main__":
    loaders, classes = build_loaders(batch_size=4, num_workers=0)
    x, y = next(iter(loaders["val"]))
    print("classes", classes, "batch", tuple(x.shape))
'''


def export_bundle(name, splits, cache, boxes, classes, report, out_dir):
    stage = out_dir / "bundle" / f"medi_mercy_output_{name}"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "manifests").mkdir(parents=True)
    resize = transforms.Resize((INPUT_SIZE, INPUT_SIZE), antialias=True)
    rows = []
    for split, frame in splits.items():
        f = frame.copy()
        f["preprocessed_path"] = [f"preprocessed/{split}/{l}/{u}.jpg" for l, u in zip(f["label"], f["uid"])]
        for u, dest in zip(f["uid"], f["preprocessed_path"]):
            rows.append((cache / name / f"{u}.jpg", stage / dest))
        f[["path", "label", "patient", "preprocessed_path"]].rename(columns={"path": "relative_path"}).assign(
            split=split).to_csv(stage / "manifests" / f"{split}.csv", index=False)

    def write(job):
        src, dest = job
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as image:
            resize(image.convert("RGB")).save(dest, "JPEG", quality=JPEG_QUALITY)
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(write, rows))
    steps = CANDIDATES[name]["steps"]
    baked = [{"name": "grayscale", "params": {}}]
    if "crop" in steps:
        baked.append({"name": "lung_crop", "params": {"segmenter": "TorchXRayVision 1.5.7 ChestX-Det PSPNet (Left+Right Lung)",
                                                      "seg_input_size": SEG_SIZE, "threshold": SEG_THRESHOLD, "margin": 0.0,
                                                      "fallback": "폐를 못 찾으면 원본 전체", "boxes_file": "lung_boxes.csv"}})
        pd.DataFrame([{"relative_path": p, **r} for p, r in boxes.items()]).to_csv(stage / "lung_boxes.csv", index=False)
    baked.append({"name": "resize", "params": {"size": CACHE_SIZE, "interpolation": "bicubic"}})
    if "clahe" in steps:
        baked.append({"name": "clahe", "params": {"clip_limit": CLAHE_CLIP, "tile_grid": CLAHE_TILE}})
    if "gamma" in steps:
        baked.append({"name": "gamma", "params": {"gamma": GAMMA}})
    baked += [{"name": "jpeg", "params": {"quality": JPEG_QUALITY}},
              {"name": "resize", "params": {"size": INPUT_SIZE, "interpolation": "bilinear", "antialias": True}}]
    config = {"dataset": report["audit"]["adapter"], "bundle_version": f"engine-{ENGINE_VERSION}", "classes": classes,
              "chosen_preprocessing": name, "selection_reason": report["recommendation"]["reason"],
              "input_size": INPUT_SIZE,
              "baked": {"steps": baked, "jpeg_quality": JPEG_QUALITY, "note": "preprocessed/ 이미지에 이미 적용돼 있다"},
              "runtime": {"steps": [{"name": "to_tensor", "params": {}}, {"name": "normalize", "params": {}}],
                          "imagenet_mean": IMAGENET_MEAN, "imagenet_std": IMAGENET_STD},
              "augmentation": {"steps": [], "note": EXCLUDED["augmentation"]},
              "generated_at": now()}
    (stage / "preprocess_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (stage / "dataloader.py").write_text(DATALOADER_PY, encoding="utf-8")
    (stage / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (stage / "README.md").write_text(readme(report, name), encoding="utf-8")
    zip_path = out_dir / f"medi_mercy_output_{name}.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                archive.write(p, Path(stage.name) / p.relative_to(stage),
                              compress_type=zipfile.ZIP_STORED if p.suffix == ".jpg" else zipfile.ZIP_DEFLATED)
    shutil.rmtree(stage.parent)
    return zip_path


def readme(report, name):
    rec = report["recommendation"]
    rows = "\n".join(f"| {r['name']} | {r['label']} | {r['val_macro_f1']:.4f} | {r.get('flip_rate', '-')} | "
                     f"{'O' if r.get('eligible') else 'X'} |" for r in report["candidates"])
    return f"""# MEDI-MERCY 산출물 — 추천 전처리: {name}

{rec['reason']}

| 후보 | 처리 | val Macro-F1 | 차단 시험 판정 뒤집힘 | 추천 대상 |
|---|---|---|---|---|
{rows}

## 사용법
```python
from dataloader import build_loaders, class_weights
loaders, classes = build_loaders(batch_size=32)
```
이미지는 이미 {INPUT_SIZE}px이다. ToTensor + ImageNet 정규화만 적용한다.

## 모델 개선은 사용자 몫
- 앙상블, 더 큰 백본, 학습 설정 조정은 해볼 만하다
- val로 판정선을 맞추면 test 분포가 다를 때 역효과가 난다
- test는 마지막에 한 번만 연다

진단용 의료기기가 아니다. 엔진 {ENGINE_VERSION}, 생성 {report['finished_at']}
"""


def report_html(report):
    def bar(v, color="#2f7d4f"):
        return (f'<div style="background:#e6edf2;border-radius:4px;height:10px;width:220px;display:inline-block">'
                f'<div style="background:{color};height:10px;border-radius:4px;width:{max(0, min(1, v)) * 220:.0f}px"></div></div>')
    rec = report["recommendation"]
    rows = "".join(
        f"<tr style='{'background:#eef7f1' if r['name'] == rec['name'] else ''}'><td><b>{r['name']}</b><br><small>{r['label']}</small></td>"
        f"<td>{r['val_macro_f1']:.4f} {bar(r['val_macro_f1'])}</td><td>{r.get('flip_rate', '-')}</td>"
        f"<td>{'통과' if r.get('blocking_pass') else ('기준' if r['name'] == 'baseline' else '실패')}</td>"
        f"<td>{'O' if r.get('eligible') else 'X'}</td><td>{r.get('test_macro_f1', '-')}</td></tr>"
        for r in report["candidates"])
    cues = "".join(f"<tr><td>{k}</td><td>{v['separability']} {bar((v['separability'] - 0.5) * 2, '#c0564b')}</td><td>{v['meaning']}</td></tr>"
                   for k, v in report["diagnosis"]["frame_cues_dev"].items())
    a, s = report["audit"], report["split"]
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>MEDI-MERCY 리포트</title>
<style>body{{font-family:-apple-system,'Malgun Gothic',sans-serif;max-width:980px;margin:2em auto;line-height:1.55;color:#172c3c}}
table{{border-collapse:collapse;margin:.5em 0}}td,th{{border:1px solid #cdd8e0;padding:5px 9px;text-align:left}}th{{background:#e8eef8}}
.card{{background:#f4f8fb;border-radius:8px;padding:12px 16px;margin:10px 0}}</style></head><body>
<h1>MEDI-MERCY 전처리 진단 리포트</h1>
<div class="card"><b>추천: {rec['name']}</b> — {rec['reason']}</div>
<h2>1. 데이터 점검</h2><p>이미지 {a['images_usable']}장 (손상 {a['broken_count']}장) · 클래스 {a['class_counts']} · 환자 키: {a['patient_key']} · 완전 중복 그룹 {a['exact_duplicate_groups']}</p>
<h2>2. 분할</h2><p>{' / '.join(s['notes'])}</p><p>장수 {s['images']} · 환자 누수 {s['patient_leaks']} · 분할 간 중복 제거 {s['cross_split_exact_duplicates_removed']}장 · test 클래스 비율 차이(%p) {s['prior_shift_pp']}</p>
<h2>3. 지름길 진단</h2><div class="card">{report['diagnosis']['verdict']}</div><table><tr><th>구도 정보</th><th>분리도 (0.5 = 정보 없음)</th><th>의미</th></tr>{cues}</table>
<h2>4~6. 후보 비교 · 차단 시험 · 추천</h2><p>같은 ResNet18, 같은 설정, 입력만 바꿨다. 시드 {report['settings']['seeds']}, {report['settings']['epochs']} epoch, 마지막 epoch. 허용 폭 {rec['tolerance']}</p>
<table><tr><th>후보</th><th>val Macro-F1</th><th>판정 뒤집힘</th><th>차단</th><th>추천 대상</th><th>test (참고)</th></tr>{rows}</table>
<p><small>test는 추천을 동결한 뒤 1회 계산한 참고값이다. 추천에 쓰지 않았다. 차단 시험: 폐는 자르지 않고 위아래 여백만 줄여 폐 세로 비중을 {BLOCK_TARGET}로 만든 뒤 판정이 바뀐 비율.</small></p>
<h2>제외한 전처리</h2><ul>{''.join(f'<li><b>{k}</b>: {v}</li>' for k, v in EXCLUDED.items())}</ul>
<p><small>MEDI-MERCY 엔진 {ENGINE_VERSION} · {report['finished_at']} · 진단용 의료기기가 아니다</small></p></body></html>"""


# =====================================================================================
# 실행
# =====================================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="fast", choices=list(MODES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=0, help="0이면 모드 기본값")
    parser.add_argument("--max-images", type=int, default=0, help="로컬 점검용 표본 제한")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--dataset-dir", default=os.environ.get("SM_CHANNEL_DATASET", "/opt/ml/input/data/dataset"))
    parser.add_argument("--weights-dir", default=os.environ.get("SM_CHANNEL_WEIGHTS", "/opt/ml/input/data/weights"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--output-dir", default=os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"))
    parser.add_argument("--work-dir", default="/tmp/medi_mercy_engine")
    args, _ = parser.parse_known_args()

    mode = dict(MODES[args.mode])
    if args.epochs:
        mode["epochs"] = args.epochs
    try:
        import cv2  # noqa: F401
    except ImportError:
        for name in [n for n, s in CANDIDATES.items() if "clahe" in s["steps"]]:
            CANDIDATES.pop(name)
            EXCLUDED[name] = "이 컨테이너에 OpenCV가 없어 이번 실행에서 뺐다"
        log("0/7 환경", "OpenCV 없음 — CLAHE 후보를 뺀다")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work, out_dir, model_dir = Path(args.work_dir), Path(args.output_dir), Path(args.model_dir)
    for d in (work, out_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)
    started = time.time()
    report = {"engine_version": ENGINE_VERSION, "started_at": now(),
              "settings": {"mode": args.mode, "epochs": mode["epochs"], "seeds": mode["seeds"], "device": str(device),
                           "train_cfg": TRAIN_CFG, "candidates": {k: v["steps"] for k, v in CANDIDATES.items()}}}
    log("0/7 환경", f"device {device}{' (' + torch.cuda.get_device_name(0) + ')' if device.type == 'cuda' else ''} | 모드 {args.mode}")

    # ---------------- [1] 점검 ----------------
    zips = sorted(Path(args.dataset_dir).rglob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"dataset 채널에 zip이 없다: {args.dataset_dir}")
    root = work / "data"
    if root.exists():
        shutil.rmtree(root)
    log("1/7 점검", f"압축 해제 {zips[0].name} ({zips[0].stat().st_size / 1024 ** 2:.0f} MB)")
    safe_extract(zips[0], root)
    frame, report["audit"] = audit(root, args.max_images or None, args.seed)
    classes = report["audit"]["classes"]
    log("1/7 점검", f"{report['audit']['adapter']} | 이미지 {report['audit']['images_usable']}장 | 클래스 {report['audit']['class_counts']} | 손상 {report['audit']['broken_count']}")

    # ---------------- [2] 분할 ----------------
    splits, report["split"] = make_splits(frame, args.seed)
    for name, f in splits.items():
        f["uid"] = [hashlib.sha1(p.encode()).hexdigest()[:16] for p in f["path"]]
    log("2/7 분할", f"{report['split']['images']} | 환자 누수 {report['split']['patient_leaks']} | {' / '.join(report['split']['notes'])}")

    # ---------------- [3] 진단 ----------------
    weights = Path(args.weights_dir)
    seg_weight = next(iter(sorted(weights.rglob("pspnet*.pth"))), None)
    res_weight = next(iter(sorted(weights.rglob("resnet18*.pth"))), None)
    if seg_weight is None or res_weight is None:
        raise FileNotFoundError("weights 채널에 pspnet*.pth와 resnet18*.pth가 필요하다 (컨테이너는 인터넷이 없다)")
    segmenter = LungSegmenter(seg_weight, device)
    all_rows = pd.concat(splits.values()).drop_duplicates("path").to_dict("records")
    boxes = segment_all([r["path"] for r in all_rows], root, segmenter)
    report["diagnosis"] = diagnose(splits, boxes, classes)
    log("3/7 진단", report["diagnosis"]["verdict"])

    # ---------------- [4] 후보 학습 ----------------
    cache = work / "cache"
    bake(all_rows, root, boxes, cache, list(CANDIDATES))
    log("4/7 후보", f"캐시 {len(all_rows)}장 × {len(CANDIDATES)}후보")
    trained, val_rows = defaultdict(list), []
    for name in CANDIDATES:
        for seed in mode["seeds"]:
            model = train_one(name, seed, splits, cache, classes, res_weight, mode["epochs"], device, args.num_workers)
            probs = predict(model, loader_for(splits["val"], cache / name, classes, args.num_workers), device)
            y = splits["val"]["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
            val_rows.append({"name": name, "seed": seed, "val_macro_f1": macro_f1(y, probs.argmax(1), len(classes))})
            trained[name].append(model)
            log("4/7 후보", f"{name} seed {seed} val Macro-F1 {val_rows[-1]['val_macro_f1']:.4f}")
    val_df = pd.DataFrame(val_rows)
    val_mean = val_df.groupby("name")["val_macro_f1"].mean()
    if len(mode["seeds"]) > 1:
        tolerance = max(DEFAULT_TOLERANCE, round(float(2 * val_df.groupby("name")["val_macro_f1"].std().mean()), 4))
    else:
        tolerance = DEFAULT_TOLERANCE

    # ---------------- [5] 차단 시험 ----------------
    blocking, report["blocking"] = blocking_test(trained, splits["val"], root, boxes, segmenter, classes, device,
                                                 mode["blocking_images"], args.seed)
    base_flip = blocking["baseline"]["flip_rate"]
    informative = base_flip >= INFORMATIVE_FLIP
    report["blocking"].update({"baseline_flip_rate": base_flip, "informative": bool(informative),
                               "informative_if": f"기준선 판정 뒤집힘 >= {INFORMATIVE_FLIP}",
                               "pass_if": f"후보 뒤집힘 <= {BLOCKING_RATIO} x 기준선"})
    log("5/7 차단", f"기준선 판정 뒤집힘 {base_flip:.3f} (정보 있음: {informative}) | " +
        ", ".join(f"{k} {v['flip_rate']:.3f}" for k, v in blocking.items()))

    # ---------------- [6] 추천 (동결 후 test) ----------------
    use_blocking = report["diagnosis"]["shortcut_detected"] and informative
    candidates = []
    for name, spec in CANDIDATES.items():
        passed = name != "baseline" and blocking[name]["flip_rate"] <= BLOCKING_RATIO * base_flip
        candidates.append({"name": name, "label": spec["label"], "steps": spec["steps"],
                           "val_macro_f1": round(float(val_mean[name]), 4), "flip_rate": blocking[name]["flip_rate"],
                           "own_class_rate_drop": blocking[name]["own_class_rate_drop"],
                           "blocking_pass": bool(passed), "eligible": bool(passed) if use_blocking else True})
    pool = [c for c in candidates if c["eligible"]]
    warning = None
    if not pool:
        pool = [c for c in candidates if c["name"] == "baseline"]
        warning = "지름길이 발견됐지만 차단을 통과한 후보가 없다. 기준선을 쓰되 결과를 신뢰하기 어렵다"
    best = max(c["val_macro_f1"] for c in pool)
    near = [c for c in pool if c["val_macro_f1"] >= best - tolerance]
    chosen = sorted(near, key=lambda c: (len(c["steps"]), -c["val_macro_f1"]))[0]
    if use_blocking:
        reason = (f"지름길이 발견됐다({report['diagnosis']['strongest_cue']} 분리도 "
                  f"{report['diagnosis']['frame_cues_dev'][report['diagnosis']['strongest_cue']]['separability']}). "
                  f"여백만 줄였을 때 기준선은 판정의 {base_flip:.1%}가 뒤집혔다. 차단을 통과한 후보 중 val 최고 {best:.4f}와 "
                  f"허용 폭 {tolerance} 이내에서 단계가 가장 적은 {chosen['name']}을 추천한다 "
                  f"(val {chosen['val_macro_f1']:.4f}, 뒤집힘 {chosen['flip_rate']:.1%})")
    else:
        why = "지름길이 발견되지 않았다" if not report["diagnosis"]["shortcut_detected"] else "차단 시험에 정보가 없었다(기준선도 흔들리지 않음)"
        reason = (f"{why}. 모든 후보 중 val 최고 {best:.4f}와 허용 폭 {tolerance} 이내에서 단계가 가장 적은 "
                  f"{chosen['name']}을 추천한다 (val {chosen['val_macro_f1']:.4f})")
    report["recommendation"] = {"name": chosen["name"], "label": chosen["label"], "reason": reason, "warning": warning,
                                "tolerance": tolerance, "used_blocking_rule": bool(use_blocking), "frozen_at": now()}
    report["candidates"] = candidates
    (model_dir / "decision.json").write_text(json.dumps(report["recommendation"], ensure_ascii=False, indent=2), encoding="utf-8")
    log("6/7 추천", reason)

    y_test = splits["test"]["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    groups = [np.where(splits["test"]["patient"].values == p)[0] for p in splits["test"]["patient"].unique()]
    rng = np.random.default_rng(7)
    resamples = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(500)]
    preds = {}
    for c in candidates:
        probs = np.mean([predict(m, loader_for(splits["test"], cache / c["name"], classes, args.num_workers), device)
                         for m in trained[c["name"]]], axis=0)
        preds[c["name"]] = probs.argmax(1)
        c["test_macro_f1"] = round(macro_f1(y_test, preds[c["name"]], len(classes)), 4)
        c["test_recall"] = {cl: round(float((preds[c["name"]][y_test == k] == k).mean()), 4)
                            for k, cl in enumerate(classes) if (y_test == k).any()}
    diff = [macro_f1(y_test[i], preds[chosen["name"]][i], len(classes)) - macro_f1(y_test[i], preds["baseline"][i], len(classes))
            for i in resamples]
    report["test_reference"] = {
        "note": "추천을 동결한 뒤 1회 계산했다. 추천에 쓰지 않았다",
        "recommended_minus_baseline": round(float(next(c["test_macro_f1"] for c in candidates if c["name"] == chosen["name"])
                                                  - next(c["test_macro_f1"] for c in candidates if c["name"] == "baseline")), 4),
        "ci95_patient_bootstrap": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
    }
    log("6/7 test(참고)", ", ".join(f"{c['name']} {c['test_macro_f1']:.4f}" for c in candidates)
        + f" | 추천-기준선 {report['test_reference']['recommended_minus_baseline']:+.4f} {report['test_reference']['ci95_patient_bootstrap']}")

    # ---------------- [7] 산출물 ----------------
    report["excluded_preprocessing"] = EXCLUDED
    report["finished_at"] = now()
    report["minutes"] = round((time.time() - started) / 60, 1)
    zip_path = export_bundle(chosen["name"], splits, cache, boxes, classes, report, out_dir)
    report["bundle"] = zip_path.name
    for d in (model_dir, out_dir):
        (d / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (d / "report.html").write_text(report_html(report), encoding="utf-8")
    log("7/7 산출물", f"{zip_path.name} ({zip_path.stat().st_size / 1024 ** 2:.1f} MB) | report.json / report.html | 총 {report['minutes']}분")


if __name__ == "__main__":
    main()
