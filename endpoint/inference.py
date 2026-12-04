"""MEDI-MERCY v2 SageMaker Endpoint 추론 코드.

원본 흉부 X-ray 한 장을 받아, 학습 데이터와 같은 방식으로 폐를 잘라낸 뒤 ResNet18로 3분류한다.

전처리 (medi_mercy_output_v2 와 같다)
    회색조 -> 폐 분할(PSPNet, 512px) -> 폐 박스로 자르기(여유 0) -> 256px bicubic
    -> JPEG 95 -> 224px -> ImageNet 정규화

폐 분할은 TorchXRayVision 1.5.7의 ChestX-Det PSPNet과 같은 네트워크·가중치를 쓴다.
torchxrayvision 패키지 전체는 scikit-image 등 의존성이 많아 컨테이너에 설치하지 않고,
네트워크 정의(ptsemseg, MIT)만 code/ptsemseg/ 에 넣었다. 입력 정규화와 forward는
torchxrayvision과 같은 순서로 직접 구현했다.

model.tar.gz 구조
    best_model.pth, class_names.json, preprocess_config.json, metadata.json ...  (Training Job 산출물)
    pspnet_chestxray_best_model_4.pth                                         (폐 분할 가중치)
    code/inference.py, code/ptsemseg/                                         (이 파일)

요청: Content-Type image/jpeg | image/png | application/x-image, 본문은 이미지 바이트
응답: JSON {pred_label, probabilities, lung_found, box, original_size, warning, model}
"""
import io
import json
import math
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ptsemseg.pspnet import pspnet  # noqa: E402

SEG_TARGETS = ["Left Clavicle", "Right Clavicle", "Left Scapula", "Right Scapula", "Left Lung", "Right Lung",
               "Left Hilus Pulmonis", "Right Hilus Pulmonis", "Heart", "Aorta", "Facies Diaphragmatica",
               "Mediastinum", "Weasand", "Spine"]
LUNG_IDX = [SEG_TARGETS.index("Left Lung"), SEG_TARGETS.index("Right Lung")]
SEG_WEIGHT = "pspnet_chestxray_best_model_4.pth"
MIN_LUNG_AREA, MIN_SINGLE_LUNG = 0.05, 0.01
MAX_PIXELS = 40_000_000          # 비정상적으로 큰 이미지는 거부한다
ACCEPTED = {"image/jpeg", "image/jpg", "image/png", "application/x-image", "application/octet-stream"}

torch.set_num_threads(max(1, (os.cpu_count() or 2)))


class LungSegmenter(nn.Module):
    """torchxrayvision.baseline_models.chestx_det.PSPNet 과 같은 forward."""

    def __init__(self, weight_path):
        super().__init__()
        self.model = pspnet(len(SEG_TARGETS))
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in state.items()))
        self.model.eval()
        self.normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    @torch.no_grad()
    def forward(self, x):                       # x: [B,1,512,512], 범위 [-1024, 1024]
        x = x.repeat(1, 3, 1, 1)
        x = (x + 1024) / 2048
        return self.model(self.normalize(x))


def model_fn(model_dir):
    config = json.load(open(os.path.join(model_dir, "preprocess_config.json"), encoding="utf-8"))
    names = json.load(open(os.path.join(model_dir, "class_names.json"), encoding="utf-8"))
    crop = next(s for s in config["baked"]["steps"] if s["name"] == "lung_crop")["params"]
    classifier = models.resnet18(weights=None)
    classifier.fc = nn.Linear(classifier.fc.in_features, len(names["classes"]))
    classifier.load_state_dict(torch.load(os.path.join(model_dir, "best_model.pth"), map_location="cpu"))
    classifier.eval()
    # zip 이미지와 같은 경로: 256 JPEG -> 224 리사이즈 -> JPEG 95 저장 -> 텐서
    # 배포 모델은 zip(224px JPEG)으로 학습했다. 마지막 JPEG를 빼면 확률이 최대 0.16 달라진다 (로컬 확인)
    resize_224 = transforms.Resize((config["input_size"], config["input_size"]), antialias=True)
    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(config["runtime"]["imagenet_mean"], config["runtime"]["imagenet_std"]),
    ])
    meta = {}
    if os.path.exists(os.path.join(model_dir, "metadata.json")):
        meta = json.load(open(os.path.join(model_dir, "metadata.json"), encoding="utf-8"))
    return {"classifier": classifier, "segmenter": LungSegmenter(os.path.join(model_dir, SEG_WEIGHT)),
            "classes": names["classes"], "to_tensor": to_tensor, "resize_224": resize_224,
            "seg_size": crop["seg_input_size"], "threshold": crop["threshold"], "margin": crop["margin"],
            "cache_size": 256, "jpeg_quality": config["baked"]["jpeg_quality"],
            "model_name": meta.get("training_job_name") or meta.get("architecture") or "resnet18",
            "selected_epoch": selected_epoch(model_dir)}


def selected_epoch(model_dir):
    path = os.path.join(model_dir, "metrics.json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8")).get("best_epoch")
    return None


def input_fn(body, content_type):
    kind = (content_type or "").split(";")[0].strip().lower()
    if kind not in ACCEPTED:
        raise ValueError(f"지원하지 않는 Content-Type: {content_type}. image/jpeg 또는 image/png로 보낸다")
    if isinstance(body, (bytearray, memoryview)):
        body = bytes(body)
    image = Image.open(io.BytesIO(body))
    image.load()
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("이미지가 너무 크다")
    return image


def lung_box(gray, artifacts):
    height, width = gray.shape
    size = artifacts["seg_size"]
    x = torch.from_numpy(((2 * (gray / 255.0) - 1.0) * 1024).astype(np.float32))[None, None]
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    p = torch.sigmoid(artifacts["segmenter"](x))[0, LUNG_IDX].float().numpy()
    left, right = p[0] > artifacts["threshold"], p[1] > artifacts["threshold"]
    union = left | right
    ok = bool(union.mean() >= MIN_LUNG_AREA and min(left.mean(), right.mean()) >= MIN_SINGLE_LUNG)
    if not ok:
        return (0, 0, width, height), False
    ys, xs = np.nonzero(union)
    x0, x1 = xs.min() / size * width, (xs.max() + 1) / size * width
    y0, y1 = ys.min() / size * height, (ys.max() + 1) / size * height
    margin, bw, bh = artifacts["margin"], x1 - x0, y1 - y0
    return (max(0, int(math.floor(x0 - margin * bw))), max(0, int(math.floor(y0 - margin * bh))),
            min(width, int(math.ceil(x1 + margin * bw))), min(height, int(math.ceil(y1 + margin * bh)))), True


def preprocess(image, artifacts):
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    box, ok = lung_box(gray, artifacts)
    x0, y0, x1, y1 = box
    cropped = np.rint(gray).astype(np.uint8)[y0:y1, x0:x1]
    size = artifacts["cache_size"]
    square = Image.fromarray(cropped).convert("RGB").resize((size, size), Image.BICUBIC)
    square = Image.fromarray(np.asarray(square.convert("L"))).convert("RGB")
    square = jpeg_roundtrip(square, artifacts["jpeg_quality"])                       # 256px 캐시
    small = jpeg_roundtrip(artifacts["resize_224"](square), artifacts["jpeg_quality"])  # zip의 224px 이미지
    info = {"lung_found": ok, "box": [int(v) for v in box], "original_size": [int(gray.shape[1]), int(gray.shape[0])]}
    return artifacts["to_tensor"](small), info


def jpeg_roundtrip(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


@torch.no_grad()
def predict_fn(image, artifacts):
    started = time.perf_counter()
    tensor, info = preprocess(image, artifacts)
    probabilities = torch.softmax(artifacts["classifier"](tensor[None]).float(), 1)[0].numpy()
    index = int(probabilities.argmax())
    return {
        # 수업 웹(EC2 Flask index.html)과 Lambda가 읽는 필드
        "model_id": "MEDI-MERCY_v2_lungcrop_resnet18",
        "selected_epoch": artifacts["selected_epoch"],
        "predicted_label": artifacts["classes"][index],
        "model_elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        # MEDI-MERCY 추가 필드
        "pred_label": artifacts["classes"][index],
        "probabilities": {c: round(float(p), 6) for c, p in zip(artifacts["classes"], probabilities)},
        **info,
        "warning": None if info["lung_found"] else "폐를 찾지 못해 원본 전체로 판정했다. 결과를 신뢰하기 어렵다",
        "model": artifacts["model_name"],
        "notice": "연구용 프로토타입이다. 진단에 쓰지 않는다",
    }


def output_fn(prediction, accept):
    return json.dumps(prediction, ensure_ascii=False), "application/json"
