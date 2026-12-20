"""TTS 블라인드 청취 테스트용 샘플 생성 스크립트 (ADR 0003 §6-2, #51).

대표 답변 20개 × 안내 스타일 4종 = 80개 텍스트(`evals/tts_texts.jsonl`)를 읽어
ElevenLabs TTS로 MP3 샘플과 블라인드 평가 매니페스트를 생성한다.
숫자·단위·날짜 읽기 항목은 `tags` 필드로 구분된다.

실행:
  1) ElevenLabs 샘플 생성 (ELEVENLABS_API_KEY 필요):
     uv run python -m evals.tts_samples out/elevenlabs_v3 --blind
     uv run python -m evals.tts_samples out/elevenlabs_flash --model eleven_flash_v2_5 --blind
  2) 외부 제공자(Typecast, Chirp 3 HD) 비교용 텍스트 CSV 내보내기 (키 불필요):
     uv run python -m evals.tts_samples out/texts --export-only
"""

import argparse
import csv
import json
import os
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from pydantic import BaseModel, Field, SecretStr

from app.config import Settings
from app.style import STYLE_IDS, StyleId
from app.voice import service as voice

DEFAULT_TEXTS_PATH = Path(__file__).parent / "tts_texts.jsonl"


class TtsTextItem(BaseModel):
    """청취 테스트용 텍스트 한 건."""

    item_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    style: StyleId
    tags: list[str] = Field(default_factory=list)
    text: str = Field(min_length=1)


@dataclass(frozen=True)
class GeneratedSample:
    clip_id: str
    filename: str
    item_id: str
    category: str
    style: StyleId
    tags: list[str]
    provider: str
    model: str
    voice_id: str
    text: str
    bytes_written: int


def load_tts_texts(path: Path = DEFAULT_TEXTS_PATH) -> list[TtsTextItem]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [TtsTextItem.model_validate_json(line) for line in lines if line.strip()]


def select_items(
    items: Sequence[TtsTextItem],
    *,
    styles: Sequence[StyleId] | None = None,
    tags: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[TtsTextItem]:
    selected = list(items)
    if styles:
        allowed = set(styles)
        selected = [it for it in selected if it.style in allowed]
    if tags:
        required = set(tags)
        selected = [it for it in selected if required.intersection(it.tags)]
    if limit is not None:
        selected = selected[:limit]
    return selected


def plan_order(items: Sequence[TtsTextItem], *, blind: bool, seed: int) -> list[TtsTextItem]:
    ordered = list(items)
    if blind:
        random.Random(seed).shuffle(ordered)
    return ordered


def export_texts_csv(items: Sequence[TtsTextItem], path: Path) -> None:
    """외부 TTS 제공자(Typecast, Chirp 3 HD)에서도 같은 텍스트셋을 쓰도록 CSV로 내보낸다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item_id", "category", "style", "tags", "text"])
        for it in items:
            writer.writerow([it.item_id, it.category, it.style, ",".join(it.tags), it.text])


def generate_samples(
    items: Sequence[TtsTextItem],
    *,
    out_dir: Path,
    synthesize_fn: Callable[[str], bytes],
    provider: str,
    model: str,
    voice_id: str,
    blind: bool = False,
    seed: int = 42,
) -> list[GeneratedSample]:
    """텍스트 목록을 합성해 out_dir에 MP3·manifest.json·blind_key.csv를 저장한다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = plan_order(items, blind=blind, seed=seed)
    records: list[GeneratedSample] = []

    for idx, item in enumerate(ordered, start=1):
        clip_id = f"clip_{idx:03d}" if blind else f"{item.item_id}_{item.style}"
        filename = f"{clip_id}.mp3"
        audio = synthesize_fn(item.text)
        (out_dir / filename).write_bytes(audio)
        records.append(
            GeneratedSample(
                clip_id=clip_id,
                filename=filename,
                item_id=item.item_id,
                category=item.category,
                style=item.style,
                tags=list(item.tags),
                provider=provider,
                model=model,
                voice_id=voice_id,
                text=item.text,
                bytes_written=len(audio),
            )
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    key_path = out_dir / "blind_key.csv"
    with key_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "clip_id",
                "filename",
                "item_id",
                "category",
                "style",
                "tags",
                "provider",
                "model",
                "voice_id",
                "text",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r.clip_id,
                    r.filename,
                    r.item_id,
                    r.category,
                    r.style,
                    ",".join(r.tags),
                    r.provider,
                    r.model,
                    r.voice_id,
                    r.text,
                ]
            )

    return records


def _load_eval_settings() -> Settings:
    token = os.environ.get("SERVICE_TOKEN") or "eval-placeholder"
    return Settings(service_token=SecretStr(token))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TTS 블라인드 청취 테스트용 샘플 생성 (대표 답변 20개 × 스타일 4종)"
    )
    parser.add_argument("out_dir", type=Path, help="샘플 MP3와 매니페스트 저장 디렉터리")
    parser.add_argument(
        "--texts", type=Path, default=DEFAULT_TEXTS_PATH, help="입력 텍스트 JSONL 경로"
    )
    parser.add_argument(
        "--styles", nargs="+", choices=STYLE_IDS, default=None, help="생성할 안내 스타일 필터"
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        default=None,
        help="특정 태그가 붙은 항목만 선택 (예: number unit date)",
    )
    parser.add_argument("--limit", type=int, default=None, help="생성할 최대 샘플 수")
    parser.add_argument("--model", default=None, help="ElevenLabs TTS 모델 ID (기본값: TTS_MODEL)")
    parser.add_argument(
        "--voice-id", default=None, help="ElevenLabs 음성 ID (기본값: TTS_VOICE_ID)"
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="파일명을 clip_001.mp3 형식으로 무작위 섞어 블라인드 청취용으로 저장한다",
    )
    parser.add_argument("--seed", type=int, default=42, help="--blind 셔플 시드 (기본 42)")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="TTS API를 호출하지 않고 비교용 texts_export.csv만 생성한다",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    items = select_items(
        load_tts_texts(args.texts),
        styles=args.styles,
        tags=args.tags,
        limit=args.limit,
    )
    if not items:
        print("선택된 TTS 텍스트 항목이 없습니다.", file=sys.stderr)
        return 1

    if args.export_only:
        export_path = args.out_dir / "texts_export.csv"
        export_texts_csv(items, export_path)
        print(f"텍스트 {len(items)}건을 {export_path}에 저장했습니다.")
        return 0

    settings = _load_eval_settings()
    if settings.elevenlabs_api_key is None:
        print("SKIP: ELEVENLABS_API_KEY가 설정되지 않아 TTS 샘플 생성을 건너뜁니다.")
        return 0

    model = args.model or settings.tts_model
    voice_id = args.voice_id or settings.tts_voice_id
    run_settings = settings.model_copy(update={"tts_model": model})

    with httpx.Client(timeout=voice.TIMEOUT_SECONDS) as http:
        records = generate_samples(
            items,
            out_dir=args.out_dir,
            synthesize_fn=lambda text: voice.synthesize(http, run_settings, text, voice_id),
            provider="elevenlabs",
            model=model,
            voice_id=voice_id,
            blind=args.blind,
            seed=args.seed,
        )

    print(
        f"TTS 샘플 {len(records)}건을 {args.out_dir}에 생성했습니다 "
        f"(model={model}, voice_id={voice_id}, blind={args.blind})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
