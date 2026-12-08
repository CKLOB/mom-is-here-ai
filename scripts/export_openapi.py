"""openapi.json 생성. --check는 커밋된 파일이 코드와 다르면 실패한다 (ADR 0002 §5)."""

import json
import sys
from pathlib import Path

from app.main import app

PATH = Path(__file__).resolve().parent.parent / "openapi.json"


def main() -> int:
    spec = json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n"
    if "--check" in sys.argv:
        if not PATH.exists() or PATH.read_text(encoding="utf-8") != spec:
            print(
                "openapi.json이 최신이 아닙니다. `python -m scripts.export_openapi`로 갱신하세요."
            )
            return 1
        return 0
    PATH.write_text(spec, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
