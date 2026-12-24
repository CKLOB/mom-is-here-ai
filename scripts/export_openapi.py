"""openapi.json 생성. --check는 커밋된 파일이 코드와 다르면 실패한다 (ADR 0002 §5)."""

import json
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic.json_schema import JsonSchemaMode, models_json_schema

from app.calls.schemas import (
    CallContext,
    CallControl,
    CallError,
    CallSummaryMessage,
    Interrupt,
    Latency,
    Listening,
    WebSourcesMessage,
)
from app.calls.ticket import CallTicket
from app.main import app

PATH = Path(__file__).resolve().parent.parent / "openapi.json"


# FastAPI는 WebSocket 경로를 OpenAPI에 넣지 않는다. 메시지 스키마를 components.schemas에 두고
# 태그 설명에서 참조한다 (ADR 0002 §5). 앱 → AI는 검증, AI → 앱은 직렬화 모양이다
_CALL_IN: list[type[BaseModel]] = [CallTicket, CallContext, CallControl]
_CALL_OUT: list[type[BaseModel]] = [
    Listening,
    Interrupt,
    Latency,
    WebSourcesMessage,
    CallSummaryMessage,
    CallError,
]
_CALLS_TAG = {
    "name": "calls",
    "description": (
        "AI-06 실시간 통화 WebSocket `/v1/calls` (OpenAPI 경로 없음). 흐름은 "
        "`docs/api/calls-websocket.md`. 티켓 클레임 `CallTicket`, "
        "앱 → AI 텍스트 메시지 `CallContext`(첫 메시지)·`CallControl`, "
        "AI → 앱 텍스트 메시지 `Listening`·`Interrupt`·`Latency`·`WebSourcesMessage`·"
        "`CallSummaryMessage`·`CallError`."
    ),
}


def openapi() -> dict[str, Any]:
    spec = app.openapi()
    schemas = spec["components"]["schemas"]
    models: list[tuple[type[BaseModel], JsonSchemaMode]] = [
        *((m, "validation") for m in _CALL_IN),
        *((m, "serialization") for m in _CALL_OUT),
    ]
    _, defs = models_json_schema(models, ref_template="#/components/schemas/{model}")
    for name, schema in defs["$defs"].items():
        # HTTP 엔드포인트와 같이 쓰는 모델(TaskCandidate 등)은 FastAPI가 만든 것을 둔다.
        # 필드가 다르면 이름만 같은 다른 모델이다
        if name in schemas:
            if set(schemas[name].get("properties", {})) != set(schema.get("properties", {})):
                raise RuntimeError(f"통화 메시지 스키마 이름이 기존 스키마와 겹친다: {name}")
            continue
        schemas[name] = schema
    spec["components"]["schemas"] = dict(sorted(schemas.items()))
    spec["tags"] = [*spec.get("tags", []), _CALLS_TAG]
    return spec


def main() -> int:
    spec = json.dumps(openapi(), ensure_ascii=False, indent=2) + "\n"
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
