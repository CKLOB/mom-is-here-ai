"""STT 한국어 CER(Character Error Rate) 계산·측정 스크립트 (ADR 0003 §6-1, #51).

실행:
  1) 이미 얻은 전사 결과 채점 (제공자 무관, 키 불필요):
     uv run python -m evals.stt_cer score <manifest.jsonl> <hypotheses.jsonl>
  2) ElevenLabs Scribe로 녹음 파일 전사 후 CER 계산 (ELEVENLABS_API_KEY 필요):
     uv run python -m evals.stt_cer run <manifest.jsonl>

manifest.jsonl 한 줄 형식:
  {"id": "q-01", "reference": "계란 반숙 몇 분?", "condition": "quiet", "audio": "q-01.wav"}
hypotheses.jsonl 한 줄 형식:
  {"id": "q-01", "hypothesis": "계란 반숙은 몇 분 삶아야 해"}
"""

import argparse
import json
import mimetypes
import os
import re
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from pydantic import BaseModel, SecretStr

from app.config import Settings
from app.voice import service as voice

_AUDIO_TYPES: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}
_WHITESPACE = re.compile(r"\s+")


class SttSample(BaseModel):
    """정답 전사 한 건."""

    id: str
    reference: str
    condition: str = "default"
    audio: str | None = None


class SttHypothesis(BaseModel):
    """STT 제공자가 반환한 전사 결과 한 건."""

    id: str
    hypothesis: str


@dataclass(frozen=True)
class UtteranceCer:
    id: str
    condition: str
    reference: str
    hypothesis: str
    edits: int
    ref_length: int
    cer: float


@dataclass(frozen=True)
class ConditionCer:
    count: int
    edits: int
    ref_length: int
    cer: float


@dataclass(frozen=True)
class CerReport:
    total: int
    edits: int
    ref_length: int
    cer: float
    by_condition: dict[str, ConditionCer]
    missing: list[str]
    items: list[UtteranceCer]


def normalize_text(text: str, *, ignore_spaces: bool = True) -> str:
    """한국어 STT CER 비교를 위해 문장부호·유니코드·공백을 정규화한다."""
    normalized = unicodedata.normalize("NFC", text).lower()
    chars = [
        ch
        for ch in normalized
        if not unicodedata.category(ch).startswith("P") and ch not in {"~", "·", "…"}
    ]
    cleaned = "".join(chars)
    if ignore_spaces:
        return _WHITESPACE.sub("", cleaned)
    return _WHITESPACE.sub(" ", cleaned).strip()


def edit_distance(reference: str, hypothesis: str) -> int:
    """두 문자열의 문자 단위 Levenshtein 편집 거리를 계산한다."""
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference

    prev = list(range(len(hypothesis) + 1))
    for i, r_ch in enumerate(reference, start=1):
        curr = [i] + [0] * len(hypothesis)
        for j, h_ch in enumerate(hypothesis, start=1):
            cost = 0 if r_ch == h_ch else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def _ratio(edits: int, ref_length: int) -> float:
    if ref_length == 0:
        return 0.0 if edits == 0 else 1.0
    return edits / ref_length


def score_utterance(
    sample: SttSample, hypothesis: str, *, ignore_spaces: bool = True
) -> UtteranceCer:
    """단일 발화의 정규화 CER을 계산한다."""
    ref_norm = normalize_text(sample.reference, ignore_spaces=ignore_spaces)
    hyp_norm = normalize_text(hypothesis, ignore_spaces=ignore_spaces)
    edits = edit_distance(ref_norm, hyp_norm)
    ref_len = len(ref_norm)
    return UtteranceCer(
        id=sample.id,
        condition=sample.condition,
        reference=sample.reference,
        hypothesis=hypothesis,
        edits=edits,
        ref_length=ref_len,
        cer=_ratio(edits, ref_len),
    )


def score_stt(
    samples: Sequence[SttSample],
    hypotheses: Sequence[SttHypothesis],
    *,
    ignore_spaces: bool = True,
) -> CerReport:
    """전체 평가셋과 녹음 조건별 micro-averaged CER을 계산한다."""
    if not samples:
        raise ValueError("평가할 정답 전사가 비어 있습니다.")

    by_id = {h.id: h.hypothesis for h in hypotheses}
    sample_ids = {s.id for s in samples}
    unknown = by_id.keys() - sample_ids
    if unknown:
        raise ValueError(f"manifest에 없는 id: {', '.join(sorted(unknown))}")

    missing: list[str] = []
    items: list[UtteranceCer] = []
    cond_counts: dict[str, int] = defaultdict(int)
    cond_edits: dict[str, int] = defaultdict(int)
    cond_ref_len: dict[str, int] = defaultdict(int)

    for sample in samples:
        if sample.id not in by_id:
            missing.append(sample.id)
            hyp_text = ""
        else:
            hyp_text = by_id[sample.id]
        item = score_utterance(sample, hyp_text, ignore_spaces=ignore_spaces)
        items.append(item)
        cond_counts[sample.condition] += 1
        cond_edits[sample.condition] += item.edits
        cond_ref_len[sample.condition] += item.ref_length

    total_edits = sum(item.edits for item in items)
    total_ref_len = sum(item.ref_length for item in items)
    by_condition = {
        cond: ConditionCer(
            count=cond_counts[cond],
            edits=cond_edits[cond],
            ref_length=cond_ref_len[cond],
            cer=_ratio(cond_edits[cond], cond_ref_len[cond]),
        )
        for cond in sorted(cond_counts)
    }
    return CerReport(
        total=len(items),
        edits=total_edits,
        ref_length=total_ref_len,
        cer=_ratio(total_edits, total_ref_len),
        by_condition=by_condition,
        missing=missing,
        items=items,
    )


def load_manifest(path: Path) -> list[SttSample]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [SttSample.model_validate_json(line) for line in lines if line.strip()]


def load_hypotheses(path: Path) -> list[SttHypothesis]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [SttHypothesis.model_validate_json(line) for line in lines if line.strip()]


def audio_content_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _AUDIO_TYPES:
        return _AUDIO_TYPES[ext]
    guessed, _ = mimetypes.guess_type(path.name)
    if guessed and guessed.startswith("audio/"):
        return guessed
    return "audio/wav"


def transcribe_manifest(
    samples: Sequence[SttSample],
    *,
    base_dir: Path,
    transcribe_fn: Callable[[bytes, str], str],
) -> list[SttHypothesis]:
    """manifest의 각 오디오 파일을 전사해 SttHypothesis 목록을 돌려준다."""
    results: list[SttHypothesis] = []
    for sample in samples:
        if not sample.audio:
            raise ValueError(f"audio 경로가 비어 있습니다: {sample.id}")
        audio_path = Path(sample.audio)
        if not audio_path.is_absolute():
            audio_path = base_dir / audio_path
        data = audio_path.read_bytes()
        text = transcribe_fn(data, audio_content_type(audio_path))
        results.append(SttHypothesis(id=sample.id, hypothesis=text))
    return results


def _load_eval_settings() -> Settings:
    """SERVICE_TOKEN 없이도 .env에서 음성 설정만 읽을 수 있게 Settings를 만든다."""
    token = os.environ.get("SERVICE_TOKEN") or "eval-placeholder"
    return Settings(service_token=SecretStr(token))


def _print_report(report: CerReport, *, verbose: bool) -> None:
    print(
        f"전체 CER: {report.cer:.2%} "
        f"(편집 {report.edits} / 기준 글자 {report.ref_length}, {report.total}건)"
    )
    if report.missing:
        print(f"누락된 전사: {len(report.missing)}건 ({', '.join(report.missing)})")
    for cond, summary in report.by_condition.items():
        print(
            f"  [{cond}] CER {summary.cer:.2%} "
            f"(편집 {summary.edits} / 기준 글자 {summary.ref_length}, {summary.count}건)"
        )
    if verbose:
        for item in report.items:
            print(
                f"  - {item.id} [{item.condition}] CER={item.cer:.2%} "
                f"ref={item.reference!r} hyp={item.hypothesis!r}"
            )


def _write_report(path: Path, report: CerReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="STT 한국어 CER 계산·측정 도구")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--keep-spaces",
        action="store_true",
        help="공백을 제거하지 않고 CER을 계산한다 (기본값: 공백 무시)",
    )
    common.add_argument("--out", type=Path, help="결과 JSON 저장 경로")
    common.add_argument("--verbose", action="store_true", help="발화별 세부 CER 출력")

    score_p = sub.add_parser("score", parents=[common], help="전사 결과 JSONL의 CER을 계산한다")
    score_p.add_argument("manifest", type=Path, help="정답 전사 JSONL")
    score_p.add_argument("hypotheses", type=Path, help="제공자 전사 JSONL")

    run_p = sub.add_parser(
        "run",
        parents=[common],
        help="ElevenLabs Scribe로 manifest 오디오를 전사하고 CER을 계산한다",
    )
    run_p.add_argument("manifest", type=Path, help="정답 전사와 오디오 경로 JSONL")
    run_p.add_argument("--save-hypotheses", type=Path, help="전사 결과를 JSONL로 저장할 경로")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    ignore_spaces = not args.keep_spaces

    samples = load_manifest(args.manifest)

    if args.command == "score":
        hypotheses = load_hypotheses(args.hypotheses)
    else:
        settings = _load_eval_settings()
        if settings.elevenlabs_api_key is None:
            print("SKIP: ELEVENLABS_API_KEY가 설정되지 않아 STT 실행을 건너뜁니다.")
            return 0
        with httpx.Client(timeout=voice.TIMEOUT_SECONDS) as http:
            hypotheses = transcribe_manifest(
                samples,
                base_dir=args.manifest.parent,
                transcribe_fn=lambda data, ct: voice.transcribe(http, settings, data, ct),
            )
        if args.save_hypotheses:
            args.save_hypotheses.parent.mkdir(parents=True, exist_ok=True)
            lines = [h.model_dump_json() for h in hypotheses]
            args.save_hypotheses.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = score_stt(samples, hypotheses, ignore_spaces=ignore_spaces)
    _print_report(report, verbose=args.verbose)
    if args.out:
        _write_report(args.out, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
