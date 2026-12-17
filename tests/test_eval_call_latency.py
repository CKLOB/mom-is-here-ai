import asyncio
import hashlib
import json
import time
import wave
from pathlib import Path
from typing import Any

import pytest

from app.calls.ticket import verify
from evals.call_latency import (
    TurnMeasurement,
    build_report,
    chunk_pcm,
    load_pcm_audio,
    main,
    measure_turn,
    percentile,
    sign_ticket,
    summarize_latencies,
)


def _write_wav(
    path: Path,
    *,
    frames: bytes = b"\x00\x00" * 1600,
    channels: int = 1,
    sampwidth: int = 2,
    framerate: int = 16000,
) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(framerate)
        wf.writeframes(frames)
    return path


def test_sign_ticket_passes_server_verification() -> None:
    ctx = json.dumps({"style": "gentle", "history": []}, ensure_ascii=False)
    secret = b"test-call-secret"
    now = time.time()
    token = sign_ticket(ctx, secret, exp=now + 60, persona="mom")

    claims = verify(token, secret, now=now)
    assert claims.ctx_hash == hashlib.sha256(ctx.encode("utf-8")).hexdigest()
    assert claims.persona == "mom"
    assert claims.sub == "bench-user"


def test_load_pcm_audio_validates_wav_and_pcm(tmp_path: Path) -> None:
    wav_path = _write_wav(tmp_path / "ok.wav", frames=b"\x01\x02" * 640)
    pcm = load_pcm_audio(wav_path)
    assert len(pcm) == 1280
    assert len(chunk_pcm(pcm, frame_ms=20)) == 2

    pcm_path = tmp_path / "ok.pcm"
    pcm_path.write_bytes(b"\x00\x01" * 320)
    assert len(load_pcm_audio(pcm_path)) == 640

    bad_rate = _write_wav(tmp_path / "44k.wav", framerate=44100)
    with pytest.raises(ValueError, match="16000Hz"):
        load_pcm_audio(bad_rate)

    stereo = _write_wav(tmp_path / "stereo.wav", channels=2)
    with pytest.raises(ValueError, match="모노"):
        load_pcm_audio(stereo)

    bad_pcm = tmp_path / "odd.pcm"
    bad_pcm.write_bytes(b"\x00\x01\x02")
    with pytest.raises(ValueError, match="짝수"):
        load_pcm_audio(bad_pcm)


def test_percentile_and_report_pass_fail() -> None:
    assert percentile([100.0], 50.0) == 100.0
    assert percentile([100.0], 95.0) == 100.0
    values = [float(i * 100) for i in range(1, 21)]  # 100 .. 2000
    assert percentile(values, 50.0) == pytest.approx(1050.0)
    assert percentile(values, 95.0) == pytest.approx(1905.0)

    summary = summarize_latencies([200.0, 400.0, 600.0])
    assert summary.count == 3
    assert summary.p50_ms == 400.0

    turns = [
        TurnMeasurement(
            "t1", round_trip_ms=400.0, server_stt_to_first_audio_ms=250, audio_bytes_received=640
        ),
        TurnMeasurement(
            "t2", round_trip_ms=900.0, server_stt_to_first_audio_ms=500, audio_bytes_received=640
        ),
    ]
    ok_report = build_report(turns, target_p95_ms=1500.0)
    assert ok_report.passed is True
    assert ok_report.server is not None
    assert ok_report.server.p50_ms == 375.0

    slow_report = build_report(turns, target_p95_ms=500.0)
    assert slow_report.passed is False


class FakeCallSocket:
    """/v1/calls 서버 응답 순서를 재현하는 테스트용 소켓."""

    def __init__(self, *, reply_after_frames: int = 2, error_on_start: bool = False) -> None:
        self.sent: list[str | bytes] = []
        self._incoming: asyncio.Queue[str | bytes] = asyncio.Queue()
        self._audio_frames = 0
        self._reply_after_frames = reply_after_frames
        self._error_on_start = error_on_start
        self._replied = False

    async def send(self, data: str | bytes) -> Any:
        self.sent.append(data)
        if isinstance(data, str):
            payload = json.loads(data)
            if payload.get("type") == "end":
                await self._incoming.put(
                    json.dumps({"type": "summary", "summary": "", "taskCandidates": []})
                )
            elif self._error_on_start:
                await self._incoming.put(
                    json.dumps(
                        {
                            "type": "error",
                            "problem": {"status": 422, "code": "INVALID_INPUT", "detail": "bad"},
                        }
                    )
                )
            else:
                await self._incoming.put(b"intro-pcm")
                await self._incoming.put(json.dumps({"type": "listening"}))
        else:
            self._audio_frames += 1
            if not self._replied and self._audio_frames >= self._reply_after_frames:
                self._replied = True
                await self._incoming.put(b"reply-audio-chunk")
                await self._incoming.put(
                    json.dumps({"type": "latency", "sttFinalToFirstAudioMs": 312})
                )

    async def recv(self) -> str | bytes:
        return await self._incoming.get()


def test_measure_turn_records_round_trip_and_server_latency() -> None:
    ws = FakeCallSocket(reply_after_frames=2)
    ctx = json.dumps({"style": "gentle", "history": []})
    now = 10.0

    def fake_clock() -> float:
        nonlocal now
        now += 0.1
        return now

    result = asyncio.run(
        measure_turn(
            ws,
            turn_id="sample-1",
            ctx_json=ctx,
            frames=[b"\x00\x01" * 320, b"\x00\x02" * 320],
            frame_interval_s=0.0,
            silence_ms=100,
            response_timeout_s=2.0,
            clock=fake_clock,
        )
    )
    assert result.turn_id == "sample-1"
    assert result.server_stt_to_first_audio_ms == 312
    assert result.audio_bytes_received == len(b"reply-audio-chunk")
    assert result.round_trip_ms > 0.0
    assert json.loads(str(ws.sent[-1])) == {"type": "end"}


def test_measure_turn_raises_on_server_error() -> None:
    ws = FakeCallSocket(error_on_start=True)
    with pytest.raises(RuntimeError, match="통화 시작 오류"):
        asyncio.run(
            measure_turn(
                ws,
                turn_id="err",
                ctx_json=json.dumps({"style": "gentle", "history": []}),
                frames=[b"\x00\x00" * 320],
                frame_interval_s=0.0,
            )
        )


def test_cli_skips_cleanly_without_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    wav_path = _write_wav(tmp_path / "q1.wav")
    monkeypatch.delenv("CALL_TICKET_SECRET", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

    assert main([str(wav_path)]) == 0
    out = capsys.readouterr().out
    assert "SKIP:" in out
    assert "CALL_TICKET_SECRET" in out
