"""Smart Turn v3.2의 판단 시간과 최대 메모리를 잰다 (#120).

이 파일 하나만 서버로 옮겨도 돌게 레포의 다른 모듈을 쓰지 않는다.
실행 명령과 결과: docs/bench/smart-turn.md
"""

import argparse
import hashlib
import importlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Audio = NDArray[np.float32]

RATE = 16_000
WINDOW = 8 * RATE

MODEL = "smart-turn-v3.2-cpu.onnx"
MODEL_REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
MODEL_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
MODEL_URL = f"https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/{MODEL_REVISION}/{MODEL}"

_WARMUP = 5
# 특징 추출의 행렬 계산도 같은 스레드 수로 묶는다
_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def fit_window(audio: Audio) -> Audio:
    """모델 입력 길이(8초)에 맞춘다. 길면 앞을 자르고 짧으면 앞을 0으로 채운다."""
    tail = audio[-WINDOW:]
    return np.pad(tail, (WINDOW - len(tail), 0))


def check_sha256(data: bytes, expected: str) -> None:
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"모델의 SHA-256이 다릅니다: {actual}")


def fetch_model(folder: Path) -> Path:
    """폴더에 없으면 고정한 리비전에서 받는다. 이미 있는 파일도 해시를 확인한다."""
    path = folder / MODEL
    if path.exists():
        check_sha256(path.read_bytes(), MODEL_SHA256)
        return path
    with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
        data = response.read()
    check_sha256(data, MODEL_SHA256)
    path.write_bytes(data)
    return path


class SmartTurn:
    """공식 추론 코드와 같은 전처리·세션 설정을 쓴다.

    https://github.com/pipecat-ai/smart-turn/blob/main/inference.py
    """

    def __init__(self, model: Path, threads: int) -> None:
        # 레포 의존성이 아니라 `uv run --with`로만 넣는다
        ort: Any = importlib.import_module("onnxruntime")
        whisper: Any = importlib.import_module("transformers").WhisperFeatureExtractor
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._extractor = whisper(chunk_length=8)

    def features(self, audio: Audio) -> Audio:
        features: Audio = self._extractor(
            fit_window(audio),
            sampling_rate=RATE,
            return_tensors="np",
            padding="max_length",
            max_length=WINDOW,
            truncation=True,
            do_normalize=True,
        ).input_features.astype(np.float32)
        return features

    def probability(self, audio: Audio) -> float:
        """말이 끝났을 확률(0~1)."""
        return float(self._session.run(None, {"input_features": self.features(audio)})[0].item())


def _peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS는 바이트, 리눅스는 KB로 준다
    return peak / (1e6 if sys.platform == "darwin" else 1e3)


def _measure(model: Path, threads: int, runs: int) -> dict[str, float]:
    started = time.perf_counter()
    turn = SmartTurn(model, threads)
    load_s = time.perf_counter() - started
    # 입력은 늘 8초라 내용은 시간에 영향을 주지 않는다. 음성을 받지 않으려고 잡음을 쓴다
    noise = np.random.default_rng(120).standard_normal(WINDOW).astype(np.float32) * 0.1
    times = []
    feature_times = []
    for _ in range(_WARMUP + runs):
        started = time.perf_counter()
        turn.probability(noise)
        times.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        turn.features(noise)
        feature_times.append((time.perf_counter() - started) * 1000)
    p50, p95 = np.percentile(times[_WARMUP:], [50, 95])
    return {
        "threads": threads,
        "runs": runs,
        "p50_ms": round(float(p50), 1),
        "p95_ms": round(float(p95), 1),
        "feature_p50_ms": round(float(np.median(feature_times[_WARMUP:])), 1),
        "peak_mb": round(_peak_mb()),
        "load_s": round(load_s, 1),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smart Turn 판단 시간·메모리 측정 (#120)")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--one", nargs=2, metavar=("MODEL", "THREADS"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.one:
        print(json.dumps(_measure(Path(args.one[0]), int(args.one[1]), args.runs)))
        return 0

    print(
        f"{platform.system()} {platform.machine()}, CPU {os.cpu_count()}개, "
        f"시작할 때 부하 {os.getloadavg()[0]:.1f}"
    )
    print("| 스레드 | 횟수 | p50 | p95 | 그중 특징 추출 p50 | 최대 메모리 | 불러오기 |")
    print("|---|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as folder:
        model = fetch_model(Path(folder))
        for threads in (1, 2):
            # 최대 메모리는 프로세스 단위라 스레드 수마다 새로 띄운다
            result = subprocess.run(
                [sys.executable, __file__, "--runs", str(args.runs)]
                + ["--one", str(model), str(threads)],
                env=os.environ | dict.fromkeys(_THREAD_VARS, str(threads)),
                stdout=subprocess.PIPE,
                check=True,
            )
            r = json.loads(result.stdout)
            print(
                f"| {threads} | {r['runs']} | {r['p50_ms']}ms | {r['p95_ms']}ms "
                f"| {r['feature_p50_ms']}ms "
                f"| {r['peak_mb']}MB | {r['load_s']}초 |"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
