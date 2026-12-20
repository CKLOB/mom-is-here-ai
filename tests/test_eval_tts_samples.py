import csv
import json
from collections import defaultdict
from pathlib import Path

import pytest

from app.style import STYLE_IDS, find_forbidden_expressions
from evals.tts_samples import (
    DEFAULT_TEXTS_PATH,
    generate_samples,
    load_tts_texts,
    main,
    select_items,
)


def test_default_tts_dataset_has_20_answers_times_4_styles_and_no_forbidden() -> None:
    items = load_tts_texts(DEFAULT_TEXTS_PATH)
    assert len(items) == 80

    styles_by_item: dict[str, set[str]] = defaultdict(set)
    all_tags: set[str] = set()
    for item in items:
        styles_by_item[item.item_id].add(item.style)
        all_tags.update(item.tags)
        assert find_forbidden_expressions(item.text) == [], f"금지 표현 발견: {item.item_id}"

    assert len(styles_by_item) == 20
    expected_styles = set(STYLE_IDS)
    for item_id, styles in styles_by_item.items():
        assert styles == expected_styles, f"{item_id} 스타일 누락: {expected_styles - styles}"
    assert {"number", "unit", "date"}.issubset(all_tags)


def test_select_items_filters_by_style_tags_and_limit() -> None:
    items = load_tts_texts(DEFAULT_TEXTS_PATH)
    dates_gentle = select_items(items, styles=["gentle"], tags=["date"])
    assert len(dates_gentle) >= 3
    assert all(it.style == "gentle" and "date" in it.tags for it in dates_gentle)

    limited = select_items(items, limit=5)
    assert len(limited) == 5


def test_generate_samples_blind_and_named_modes(tmp_path: Path) -> None:
    items = select_items(load_tts_texts(DEFAULT_TEXTS_PATH), limit=4)

    named_dir = tmp_path / "named"
    named = generate_samples(
        items,
        out_dir=named_dir,
        synthesize_fn=lambda text: text.encode("utf-8"),
        provider="elevenlabs",
        model="eleven_v3",
        voice_id="voice-1",
        blind=False,
    )
    assert [r.filename for r in named] == [
        "tts-01_gentle.mp3",
        "tts-01_thorough.mp3",
        "tts-01_cheerful.mp3",
        "tts-01_practical.mp3",
    ]
    assert (named_dir / "tts-01_gentle.mp3").read_bytes() == items[0].text.encode("utf-8")
    manifest = json.loads((named_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 4

    blind_dir = tmp_path / "blind"
    blind = generate_samples(
        items,
        out_dir=blind_dir,
        synthesize_fn=lambda text: b"mp3",
        provider="elevenlabs",
        model="eleven_flash_v2_5",
        voice_id="voice-1",
        blind=True,
        seed=7,
    )
    assert [r.filename for r in blind] == [
        "clip_001.mp3",
        "clip_002.mp3",
        "clip_003.mp3",
        "clip_004.mp3",
    ]
    with (blind_dir / "blind_key.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert {r["style"] for r in rows} == set(STYLE_IDS)


def test_cli_export_only_works_without_api_key(tmp_path: Path) -> None:
    out_dir = tmp_path / "export"
    assert main([str(out_dir), "--export-only", "--tags", "date"]) == 0
    csv_path = out_dir / "texts_export.csv"
    assert csv_path.exists()
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 12


def test_cli_skips_cleanly_without_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

    assert main([str(tmp_path / "out"), "--limit", "2"]) == 0
    assert "SKIP:" in capsys.readouterr().out
