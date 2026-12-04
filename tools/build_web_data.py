"""웹 화면에 넣을 데이터를 만든다 (내 PC에서 실행, 내 IAM 사용자 권한 사용).

만드는 파일
    web/static/data/pipelines.json   공개: 데이터 분석 + 파이프라인 박스 + 다운로드 주소(7일)
    web/private/upload_slots.json    비공개: zip 업로드용 미리 서명된 PUT 주소 10개(7일). static에 두지 않는다

EC2 역할은 S3를 읽지도 쓰지도 못한다. 그래서 서명은 여기서 하고, 결과 파일만 EC2로 보낸다.

    python3 tools/build_web_data.py            # engine_results/kermany/latest.json 기준
    python3 tools/build_web_data.py mydata
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore.config import Config

RUN = sys.argv[1] if len(sys.argv) > 1 else "kermany"
BUCKET = "aws-say3-student-dataset"
PREFIX = "students/aws-say3-13/P1/cxr/"
REGION = "ap-northeast-2"
EXPIRES = 7 * 24 * 3600            # SigV4 최대
UPLOAD_SLOTS = 10
ROOT = Path(__file__).resolve().parents[1]
OUT_PUBLIC = ROOT / "web" / "static" / "data" / "pipelines.json"
OUT_PRIVATE = ROOT / "web" / "private" / "upload_slots.json"

session = boto3.Session(profile_name="aws-say3-13", region_name=REGION)
s3 = session.client("s3", config=Config(signature_version="s3v4", region_name=REGION))


def get_json(key):
    return json.loads(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read())


def size_mb(key):
    return round(s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"] / 1024 ** 2, 1)


def download(key, filename):
    url = s3.generate_presigned_url("get_object", ExpiresIn=EXPIRES, Params={
        "Bucket": BUCKET, "Key": key, "ResponseContentDisposition": f'attachment; filename="{filename}"'})
    return {"url": url, "filename": filename, "size_mb": size_mb(key), "s3_uri": f"s3://{BUCKET}/{key}"}


STEP_LABEL = {"crop": "Lung crop", "clahe": "CLAHE", "gamma": "Gamma 1.4", "bone": "Bone suppression", "mask": "Lung mask"}
NAME = {"baseline": "Baseline", "clahe": "CLAHE", "gamma": "Gamma correction", "lung_crop": "Lung crop",
        "lung_crop_clahe": "Lung crop + CLAHE"}


def chips(steps):
    return ["Grayscale"] + [STEP_LABEL[s] for s in steps] + ["Resize 256", "Resize 224"]


meta = get_json(f"{PREFIX}engine_results/{RUN}/latest.json")
report = get_json(meta["prefix"] + "report.json")
rec, cands = report["recommendation"], report["candidates"]
finished = report["finished_at"]

# ---------------- WORST: 차단에 실패한 후보 중 test(참고)가 가장 낮은 것 ----------------
failed = [c for c in cands if not c["eligible"]] or cands
worst = min(failed, key=lambda c: c["test_macro_f1"])["name"]

pipelines = []
order = sorted(cands, key=lambda c: (c["name"] != rec["name"], not c["eligible"], -c["val_macro_f1"]))
for c in order:
    badge = "best" if c["name"] == rec["name"] else ("worst" if c["name"] == worst else None)
    if c["name"] == "baseline":
        blocking = "Baseline"
    elif not report["blocking"]["informative"]:
        blocking = "N/A"
    else:
        blocking = "Pass" if c["blocking_pass"] else "Fail"
    flip = f"{c['flip_rate']:.1%}"
    if badge == "best":
        verdict = (f"추천. Shortcut이 발견된 데이터에서 reframing test를 통과한 후보 중 val Macro-F1이 가장 높은 후보와 "
                   f"허용 폭({rec['tolerance']}) 안에 있고, 처리 단계가 가장 적다. 여백을 잘라도 판정이 {flip}만 바뀌었다")
    elif badge == "worst":
        verdict = (f"Reframing test에 실패한 후보 중 test Macro-F1이 가장 낮다. 여백만 잘라도 판정이 {flip} 바뀌었다. "
                   "모델이 폐가 아니라 사진 구도를 보고 있다는 뜻이다")
    elif c["name"] == "baseline":
        verdict = (f"비교 기준. 여백만 잘라도 판정이 {flip} 바뀌었다. val 점수는 가장 높지만, 그 점수의 일부는 shortcut에서 나온다")
    elif c["eligible"]:
        verdict = f"Reframing test는 통과했다(flip rate {flip}). 추천보다 단계가 많아 BEST가 되지 않았다"
    else:
        verdict = f"Reframing test 실패(flip rate {flip}). 화질은 바꾸지만 사진 구도는 그대로라 shortcut이 남는다"
    item = {
        "id": f"run-{meta['prefix'].rstrip('/').split('/')[-1]}-{c['name']}",
        "group": "Engine run", "title": NAME.get(c["name"], c["name"]), "key": c["name"],
        "steps": chips(c["steps"]), "created_at": finished, "status": "done", "badge": badge,
        "metrics": {"val_macro_f1": c["val_macro_f1"], "flip_rate": c["flip_rate"], "blocking": blocking,
                    "test_macro_f1": c["test_macro_f1"], "test_recall": c.get("test_recall", {}),
                    "own_class_rate_drop": c.get("own_class_rate_drop", {})},
        "verdict": verdict, "eligible": c["eligible"],
        "settings": f"ResNet18 · seed {', '.join(map(str, report['settings']['seeds']))} · {report['settings']['epochs']} epochs · last epoch",
        "download": download(meta["prefix"] + report["bundle"], report["bundle"]) if c["name"] == rec["name"] else None,
    }
    pipelines.append(item)

# ---------------- 이전 버전 (오래된 순서로 오른쪽) ----------------
v2 = get_json(PREFIX + "final/training_job_v2_summary.json")
pipelines.append({
    "id": "release-v2", "group": "Release", "title": "v2 · Lung crop dataset", "key": "v2",
    "steps": chips(["crop"]), "created_at": "2026-10-20T07:51:04+00:00", "status": "done", "badge": None,
    "metrics": {"val_macro_f1": round(v2["val_image_macro_f1"], 4), "test_macro_f1": round(v2["test_image_macro_f1"], 4),
                "test_recall": {k.split("_")[-1] if False else k: round(v, 4) for k, v in (v2.get("test_per_class_recall") or {}).items()},
                "blocking": "Pass (6/6 CNNs)"},
    "verdict": "CNN 6종에 똑같이 넣어 6개 모두 test Macro-F1이 올라 확정한 버전(평균 +0.102). 이 데이터로 배포 모델을 SageMaker Training Job에서 학습했다",
    "settings": "ResNet18 · SageMaker Training Job · seed 42 · 15 epochs · last epoch",
    "download": download(PREFIX + "deliverables/medi_mercy_output_v2.zip", "medi_mercy_output_v2.zip"),
})
v1 = get_json(PREFIX + "final/training_job_summary.json")
pipelines.append({
    "id": "release-v1", "group": "Release", "title": "v1 · Baseline dataset", "key": "v1",
    "steps": ["Grayscale", "Resize 224"], "created_at": "2026-10-15T07:04:59+00:00", "status": "done", "badge": None,
    "metrics": {"val_macro_f1": round(v1["val_image_macro_f1"], 4), "test_macro_f1": round(v1["test_image_macro_f1"], 4),
                "test_recall": {k: round(v, 4) for k, v in (v1.get("test_per_class_recall") or {}).items()},
                "blocking": "Fail (NORMAL 99.6% → 34.9%)"},
    "verdict": "흔히 쓰는 전처리 15종을 비교했지만 차이가 없어 원본을 그대로 쓴 첫 버전. 사진 위아래 여백 shortcut이 남아 test에서 정상 사진을 많이 놓쳤다",
    "settings": "ResNet18 · SageMaker Training Job · seed 42 · 15 epochs · best-val epoch",
    "download": download(PREFIX + "deliverables/medi_mercy_output.zip", "medi_mercy_output_v1.zip"),
})

a, s, d = report["audit"], report["split"], report["diagnosis"]
public = {
    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "links_expire_at": (datetime.now(timezone.utc) + timedelta(seconds=EXPIRES)).isoformat(timespec="seconds"),
    "dataset": {"name": "Kermany 소아 흉부 X-ray (3분류)", "s3_uri": meta["dataset"], "run": RUN, "mode": meta["mode"]},
    "analysis": {
        "images": a["images_usable"], "broken": a["broken_count"], "classes": a["classes"], "class_counts": a["class_counts"],
        "patients": a["patients"], "patient_key": a["patient_key"], "duplicates": a["exact_duplicate_groups"],
        "size_median": a["size_median"], "split_images": s["images"], "split_counts": s["counts"],
        "patient_leaks": s["patient_leaks"], "prior_shift_pp": s["prior_shift_pp"], "split_notes": s["notes"],
        "shortcut_detected": d["shortcut_detected"], "verdict": d["verdict"], "threshold": d["threshold"],
        "cues": {k: v["separability"] for k, v in d["frame_cues_dev"].items()},
        "lung_share": d["lung_share_height_median"], "lung_not_found_rate": d["lung_not_found_rate"],
        "after_crop_residual": d["after_crop_residual"]["crop_aspect_separability"],
    },
    "direction": {
        "summary": ("사진 구도만으로 클래스가 갈린다. 그래서 구도를 없애는 Lung crop 계열을 먼저 보고, 화질 보정(CLAHE, Gamma)은 함께 비교한다"
                    if d["shortcut_detected"] else "사진 구도로는 클래스가 잘 갈리지 않는다. 화질 보정 후보를 val Macro-F1로 비교한다"),
        "recommended": rec["name"], "recommended_title": NAME.get(rec["name"], rec["name"]),
        "reason": rec["reason"], "test_reference": report["test_reference"],
        "blocking": {"baseline_flip_rate": report["blocking"]["baseline_flip_rate"], "images": report["blocking"]["images"]},
        "excluded": report["excluded_preprocessing"],
    },
    "pipelines": pipelines,
}
OUT_PUBLIC.parent.mkdir(parents=True, exist_ok=True)
OUT_PUBLIC.write_text(json.dumps(public, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------------- 업로드 칸: 미리 서명된 PUT 주소 ----------------
slots = []
stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
for i in range(1, UPLOAD_SLOTS + 1):
    key = f"{PREFIX}uploads/{stamp}-slot{i:02d}.zip"
    slots.append({"slot": i, "key": key, "s3_uri": f"s3://{BUCKET}/{key}",
                  "put_url": s3.generate_presigned_url("put_object", ExpiresIn=EXPIRES, HttpMethod="PUT",
                                                       Params={"Bucket": BUCKET, "Key": key, "ContentType": "application/zip"})})
OUT_PRIVATE.parent.mkdir(parents=True, exist_ok=True)
OUT_PRIVATE.write_text(json.dumps({"expires_at": public["links_expire_at"], "content_type": "application/zip",
                                   "slots": slots}, indent=2), encoding="utf-8")
OUT_PRIVATE.chmod(0o600)
print(f"공개 {OUT_PUBLIC.relative_to(ROOT)} (파이프라인 {len(pipelines)}개, BEST {rec['name']}, WORST {worst})")
print(f"비공개 {OUT_PRIVATE.relative_to(ROOT)} (업로드 칸 {len(slots)}개, 만료 {public['links_expire_at']})")
