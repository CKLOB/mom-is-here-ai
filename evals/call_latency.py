"""/v1/calls 실시간 통화 WebSocket 왕복 지연 p50/p95 측정 스크립트 (ADR 0003 §6-3, #51).

사용자 발화 오디오 프레임을 /v1/calls로 스트리밍하고, 마지막 발화 프레임 전송 시점부터
첫 AI 응답 오디오 프레임 수신까지의 왕복 지연(round-trip)과 서버가 보고한
sttFinalToFirstAudioMs를 함께 집계해 p50/p95를 계산한다.

실행:
  uv run python -m evals.call_latency <audio1.wav> [audio2.wav ...]
  uv run python -m evals.call_latency recordings/ --url wss://ai.example.com/v1/calls --runs 3

오디오 형식: PCM 16비트 리틀엔디언, 16kHz, 모노 (.wav 또는 .pcm)
필요 환경변수: CALL_TICKET_SECRET
  (로컬 서버 대상일 때는 ELEVENLABS_API_KEY, ANTHROPIC_API_KEY도 확인)
"""

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import os
import statistics
import sys
import time
import uuid
import wave
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

import websockets
from pydantic import SecretStr

from app.calls.service import MAX_FRAME_BYTES
from app.config import Settings
from app.style import STYLE_IDS, StyleId
from app.voice.service import CALL_SAMPLE_RATE

DEFAULT_TARGET_P95_MS = 1500.0
_BYTES_PER_SAMPLE = 2


class CallSocket(Protocol):
    """WebSocket 송수신 최소 인터페이스 (테스트용 대역과 websockets 연결을 함께 받는다)."""

    async def send(self, data: str | bytes) -> Any: ...

    async def recv(self) -> str | bytes: ...


@dataclass(frozen=True)
class TurnMeasurement:
    turn_id: str
    round_trip_ms: float
    server_stt_to_first_audio_ms: int | None
    audio_bytes_received: int


@dataclass(frozen=True)
class LatencySummary:
    count: int
    min_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float
    mean_ms: float


@dataclass(frozen=True)
class LatencyReport:
    target_p95_ms: float
    passed: bool
    round_trip: LatencySummary
    server: LatencySummary | None
    turns: list[TurnMeasurement]


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def sign_ticket(
    ctx_json: str,
    secret: bytes,
    *,
    sub: str = "bench-user",
    sid: str | None = None,
    jti: str | None = None,
    exp: float | None = None,
    persona: Literal["mom", "dad"] | None = None,
    voice_id: str | None = None,
) -> str:
    """/v1/calls 접속용 1회용 HS256 통화 티켓을 생성한다."""
    claims: dict[str, Any] = {
        "sub": sub,
        "sid": sid or f"bench-{uuid.uuid4().hex[:12]}",
        "jti": jti or uuid.uuid4().hex,
        "exp": exp if exp is not None else time.time() + 60.0,
        "ctxHash": hashlib.sha256(ctx_json.encode("utf-8")).hexdigest(),
    }
    if persona is not None:
        claims["persona"] = persona
    if voice_id is not None:
        claims["voiceId"] = voice_id

    head = _b64url(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64url(json.dumps(claims, separators=(",", ":")).encode())
    signing_input = f"{head}.{payload}".encode()
    sig = _b64url(hmac.new(secret, signing_input, hashlib.sha256).digest())
    return f"{head}.{payload}.{sig}"


def load_pcm_audio(path: Path) -> bytes:
    """16kHz 16비트 모노 WAV 또는 raw PCM 파일을 읽어 PCM 바이트를 돌려준다."""
    suffix = path.suffix.lower()
    if suffix == ".wav":
        with wave.open(str(path), "rb") as wf:
            if wf.getnchannels() != 1:
                raise ValueError(f"모노(1채널) WAV만 지원합니다: {path} ({wf.getnchannels()}채널)")
            if wf.getsampwidth() != _BYTES_PER_SAMPLE:
                raise ValueError(
                    f"16비트 PCM WAV만 지원합니다: {path} ({wf.getsampwidth() * 8}비트)"
                )
            if wf.getframerate() != CALL_SAMPLE_RATE:
                raise ValueError(
                    f"{CALL_SAMPLE_RATE}Hz WAV만 지원합니다: {path} ({wf.getframerate()}Hz)"
                )
            pcm = wf.readframes(wf.getnframes())
    elif suffix == ".pcm":
        pcm = path.read_bytes()
        if len(pcm) % _BYTES_PER_SAMPLE != 0:
            raise ValueError(f"PCM 바이트 길이는 짝수여야 합니다: {path}")
    else:
        raise ValueError(f"지원하지 않는 오디오 확장자입니다 (.wav, .pcm만 지원): {path}")

    if not pcm:
        raise ValueError(f"오디오 데이터가 비어 있습니다: {path}")
    return pcm


def chunk_pcm(
    pcm: bytes, *, frame_ms: int = 40, sample_rate: int = CALL_SAMPLE_RATE
) -> list[bytes]:
    """PCM 바이트를 통화 WebSocket 프레임 크기(기본 40ms)로 나눈다."""
    if frame_ms <= 0:
        raise ValueError("frame_ms는 0보다 커야 합니다.")
    frame_bytes = (sample_rate * _BYTES_PER_SAMPLE * frame_ms) // 1000
    if frame_bytes <= 0 or frame_bytes % _BYTES_PER_SAMPLE != 0:
        raise ValueError(f"유효하지 않은 프레임 크기입니다: {frame_bytes}바이트")
    if frame_bytes > MAX_FRAME_BYTES:
        raise ValueError(f"프레임 크기가 상한({MAX_FRAME_BYTES}바이트)을 넘습니다: {frame_bytes}")
    return [pcm[i : i + frame_bytes] for i in range(0, len(pcm), frame_bytes)]


def percentile(values: Sequence[float], p: float) -> float:
    """선형 보간(R-7)으로 p백분위수를 계산한다."""
    if not values:
        raise ValueError("백분위수를 계산할 값이 비어 있습니다.")
    if not 0.0 <= p <= 100.0:
        raise ValueError("p는 0과 100 사이여야 합니다.")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (p / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return float(ordered[low] + (ordered[high] - ordered[low]) * frac)


def summarize_latencies(values: Sequence[float]) -> LatencySummary:
    if not values:
        raise ValueError("집계할 지연 측정값이 비어 있습니다.")
    return LatencySummary(
        count=len(values),
        min_ms=round(min(values), 2),
        p50_ms=round(percentile(values, 50.0), 2),
        p95_ms=round(percentile(values, 95.0), 2),
        max_ms=round(max(values), 2),
        mean_ms=round(statistics.fmean(values), 2),
    )


def build_report(
    turns: Sequence[TurnMeasurement], *, target_p95_ms: float = DEFAULT_TARGET_P95_MS
) -> LatencyReport:
    if not turns:
        raise ValueError("측정된 턴이 없습니다.")
    rt_summary = summarize_latencies([t.round_trip_ms for t in turns])
    server_values = [
        float(t.server_stt_to_first_audio_ms)
        for t in turns
        if t.server_stt_to_first_audio_ms is not None
    ]
    server_summary = summarize_latencies(server_values) if server_values else None
    return LatencyReport(
        target_p95_ms=target_p95_ms,
        passed=rt_summary.p95_ms <= target_p95_ms,
        round_trip=rt_summary,
        server=server_summary,
        turns=list(turns),
    )


async def measure_turn(
    ws: CallSocket,
    *,
    turn_id: str,
    ctx_json: str,
    frames: Sequence[bytes],
    frame_interval_s: float = 0.04,
    silence_ms: int = 1500,
    response_timeout_s: float = 15.0,
    clock: Callable[[], float] = time.perf_counter,
) -> TurnMeasurement:
    """통화 연결 하나에서 오디오 프레임을 보내고 첫 응답 오디오까지 지연을 잰다."""
    if not frames:
        raise ValueError("전송할 오디오 프레임이 비어 있습니다.")

    # 1. 맥락 전송 후 시작 안내가 끝나고 listening이 올 때까지 기다린다
    await ws.send(ctx_json)
    deadline = clock() + response_timeout_s
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError("listening 메시지를 받지 못했습니다.")
        msg = await asyncio.wait_for(ws.recv(), timeout=remaining)
        if isinstance(msg, bytes):
            continue
        payload = json.loads(msg)
        if payload.get("type") == "listening":
            break
        if payload.get("type") == "error":
            raise RuntimeError(f"통화 시작 오류: {payload}")

    # 2. 발화 오디오 프레임 전송
    for frame in frames:
        await ws.send(frame)
        if frame_interval_s > 0:
            await asyncio.sleep(frame_interval_s)

    speech_end = clock()

    # 3. 발화 끝 감지(VAD commit)를 위해 첫 응답 오디오가 올 때까지 무음 프레임을 보낸다
    silence_frame = bytes(len(frames[0]))
    silence_steps = (
        max(1, int((silence_ms / 1000.0) / frame_interval_s)) if frame_interval_s > 0 else 1
    )

    async def send_silence() -> None:
        for _ in range(silence_steps):
            if frame_interval_s > 0:
                await asyncio.sleep(frame_interval_s)
            await ws.send(silence_frame)

    silence_task = asyncio.create_task(send_silence())
    first_audio_at: float | None = None
    server_ms: int | None = None
    audio_bytes = 0

    try:
        response_deadline = clock() + response_timeout_s
        while True:
            if first_audio_at is not None and server_ms is not None:
                break
            # 첫 오디오를 받은 뒤에는 latency 텍스트 메시지만 짧게 기다린다
            wait_limit = (
                min(0.25, response_deadline - clock())
                if first_audio_at is not None
                else response_deadline - clock()
            )
            if wait_limit <= 0:
                break
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=wait_limit)
            except TimeoutError:
                if first_audio_at is not None:
                    break
                raise TimeoutError("첫 응답 오디오를 받지 못했습니다.") from None

            if isinstance(msg, bytes):
                audio_bytes += len(msg)
                if first_audio_at is None:
                    first_audio_at = clock()
                    silence_task.cancel()
            else:
                payload = json.loads(msg)
                msg_type = payload.get("type")
                if msg_type == "latency":
                    raw_ms = payload.get("sttFinalToFirstAudioMs")
                    if isinstance(raw_ms, int):
                        server_ms = raw_ms
                elif msg_type == "error":
                    raise RuntimeError(f"통화 중 오류: {payload}")
    finally:
        silence_task.cancel()
        with suppress(asyncio.CancelledError):
            await silence_task

    if first_audio_at is None:
        raise TimeoutError("첫 응답 오디오를 받지 못했습니다.")

    # 4. 정상 종료 제어 메시지 전송 (요약 수신은 최선 노력)
    with suppress(Exception):
        await ws.send(json.dumps({"type": "end"}))
        await asyncio.wait_for(ws.recv(), timeout=1.0)

    return TurnMeasurement(
        turn_id=turn_id,
        round_trip_ms=round((first_audio_at - speech_end) * 1000.0, 2),
        server_stt_to_first_audio_ms=server_ms,
        audio_bytes_received=audio_bytes,
    )


def collect_audio_files(paths: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in {".wav", ".pcm"}))
        else:
            files.append(path)
    return files


def _load_eval_settings() -> Settings:
    token = os.environ.get("SERVICE_TOKEN") or "eval-placeholder"
    return Settings(service_token=SecretStr(token))


def _missing_keys(settings: Settings, url: str, *, skip_provider_check: bool) -> list[str]:
    missing: list[str] = []
    if settings.call_ticket_secret is None:
        missing.append("CALL_TICKET_SECRET")
    host = (urlparse(url).hostname or "").lower()
    is_local = host in {"localhost", "127.0.0.1", "::1"}
    if is_local and not skip_provider_check:
        if settings.elevenlabs_api_key is None:
            missing.append("ELEVENLABS_API_KEY")
        if settings.anthropic_api_key is None and not os.environ.get("ANTHROPIC_API_KEY"):
            missing.append("ANTHROPIC_API_KEY")
    return missing


async def _run_benchmark(
    *,
    url: str,
    secret: bytes,
    audio_files: Sequence[Path],
    runs: int,
    style: StyleId,
    persona: Literal["mom", "dad"] | None,
    frame_ms: int,
    silence_ms: int,
    timeout_s: float,
) -> list[TurnMeasurement]:
    ctx_json = json.dumps({"style": style, "history": []}, ensure_ascii=False)
    measurements: list[TurnMeasurement] = []
    for run_idx in range(1, runs + 1):
        for path in audio_files:
            frames = chunk_pcm(load_pcm_audio(path), frame_ms=frame_ms)
            ticket = sign_ticket(ctx_json, secret, persona=persona)
            turn_id = f"{path.stem}#run{run_idx}" if runs > 1 else path.stem
            async with websockets.connect(
                url, additional_headers={"Authorization": f"Bearer {ticket}"}
            ) as ws:
                measurement = await measure_turn(
                    ws,
                    turn_id=turn_id,
                    ctx_json=ctx_json,
                    frames=frames,
                    frame_interval_s=frame_ms / 1000.0,
                    silence_ms=silence_ms,
                    response_timeout_s=timeout_s,
                )
            measurements.append(measurement)
            print(
                f"  {turn_id}: 왕복 {measurement.round_trip_ms:.1f}ms"
                + (
                    f" (서버 STT확정→첫오디오 {measurement.server_stt_to_first_audio_ms}ms)"
                    if measurement.server_stt_to_first_audio_ms is not None
                    else ""
                )
            )
    return measurements


def _print_report(report: LatencyReport) -> None:
    rt = report.round_trip
    verdict = "PASS" if report.passed else "FAIL"
    print(
        f"\n왕복 지연 ({rt.count}턴): "
        f"p50={rt.p50_ms:.1f}ms, p95={rt.p95_ms:.1f}ms, "
        f"min={rt.min_ms:.1f}ms, max={rt.max_ms:.1f}ms, mean={rt.mean_ms:.1f}ms"
    )
    if report.server is not None:
        sv = report.server
        print(
            f"서버 지연 ({sv.count}턴, STT확정→첫오디오): "
            f"p50={sv.p50_ms:.1f}ms, p95={sv.p95_ms:.1f}ms, "
            f"min={sv.min_ms:.1f}ms, max={sv.max_ms:.1f}ms"
        )
    print(f"목표 p95 <= {report.target_p95_ms:.0f}ms 판정: {verdict}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="/v1/calls 실시간 통화 왕복 지연 p50/p95 측정")
    parser.add_argument("audio", type=Path, nargs="+", help="16kHz 모노 WAV/PCM 파일 또는 디렉터리")
    parser.add_argument("--url", default="ws://localhost:8000/v1/calls", help="대상 WebSocket URL")
    parser.add_argument("--style", choices=STYLE_IDS, default="gentle", help="통화 안내 스타일")
    parser.add_argument("--persona", choices=("mom", "dad"), default=None, help="통화 페르소나")
    parser.add_argument("--runs", type=int, default=1, help="파일당 반복 횟수 (기본 1)")
    parser.add_argument("--frame-ms", type=int, default=40, help="전송 프레임 길이 ms (기본 40)")
    parser.add_argument(
        "--silence-ms", type=int, default=1500, help="발화 뒤 무음 전송 길이 ms (기본 1500)"
    )
    parser.add_argument("--timeout", type=float, default=15.0, help="턴당 응답 대기 시간 초")
    parser.add_argument(
        "--target-p95-ms",
        type=float,
        default=DEFAULT_TARGET_P95_MS,
        help="p95 목표 임계값 ms (기본 1500)",
    )
    parser.add_argument(
        "--skip-provider-check",
        action="store_true",
        help="로컬 URL에서도 ELEVENLABS_API_KEY/ANTHROPIC_API_KEY 존재 검사를 생략한다",
    )
    parser.add_argument("--out", type=Path, help="결과 JSON 저장 경로")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = _load_eval_settings()
    missing = _missing_keys(settings, args.url, skip_provider_check=args.skip_provider_check)
    if missing:
        print(f"SKIP: {', '.join(missing)}가 설정되지 않아 통화 지연 측정을 건너뜁니다.")
        return 0

    audio_files = collect_audio_files(args.audio)
    if not audio_files:
        print("측정할 WAV/PCM 파일이 없습니다.", file=sys.stderr)
        return 1

    assert settings.call_ticket_secret is not None
    turns = asyncio.run(
        _run_benchmark(
            url=args.url,
            secret=settings.call_ticket_secret.get_secret_value().encode("utf-8"),
            audio_files=audio_files,
            runs=args.runs,
            style=args.style,
            persona=args.persona,
            frame_ms=args.frame_ms,
            silence_ms=args.silence_ms,
            timeout_s=args.timeout,
        )
    )
    report = build_report(turns, target_p95_ms=args.target_p95_ms)
    _print_report(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
