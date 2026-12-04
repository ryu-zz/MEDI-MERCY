"""웹 미리보기 (내 PC). 업로드는 S3로 보내지 않고 읽기만 한다.

    python3 tools/preview_web.py      -> http://127.0.0.1:8765
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
from app import UPLOADS, create_app  # noqa: E402


def fake_put(url, body, length):
    received = 0
    while True:
        chunk = body.read(1 << 20)
        if not chunk:
            break
        received += len(chunk)
    return (200 if received == length else 500), "preview"


if __name__ == "__main__":
    UPLOADS.unlink(missing_ok=True)
    print("미리보기: http://127.0.0.1:8765  (업로드는 S3로 가지 않는다)")
    try:
        create_app(lambda_client=object(), function_name="preview", s3_put=fake_put).run(host="127.0.0.1", port=8765)
    finally:
        UPLOADS.unlink(missing_ok=True)
