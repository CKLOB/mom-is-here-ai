"""운영과 같은 uvicorn 로그 설정에서 앱 로그가 한 번씩만 보이는지 본다 (#218)."""

import subprocess
import sys

_SERVE = """
import logging
import uvicorn
uvicorn.Config("app.main:app").load()
for name in ("app.calls.service", "app.calls.turn_end", "app.ai_hub", "app.knowledge.embedding"):
    logging.getLogger(name).info("info %s", name)
    logging.getLogger(name).debug("debug %s", name)
logging.getLogger("httpx").info("info httpx")
"""


def test_app_info_logs_are_printed_once_under_uvicorn() -> None:
    done = subprocess.run(
        [sys.executable, "-c", _SERVE], capture_output=True, text=True, timeout=60, check=True
    )
    lines = [line for line in done.stderr.splitlines() if "info " in line or "debug " in line]
    assert [line.split()[-1] for line in lines] == [
        "app.calls.service",
        "app.calls.turn_end",
        "app.ai_hub",
        "app.knowledge.embedding",
    ]
