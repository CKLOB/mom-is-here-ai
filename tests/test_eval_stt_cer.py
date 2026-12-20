import json
from pathlib import Path

import pytest

from evals.stt_cer import (
    SttHypothesis,
    SttSample,
    audio_content_type,
    edit_distance,
    load_hypotheses,
    load_manifest,
    main,
    normalize_text,
    score_stt,
    score_utterance,
    transcribe_manifest,
)


def test_normalize_text_strips_punctuation_and_spaces_by_default() -> None:
    assert normalize_text("계란 반숙은 몇 분 삶아야 해?") == "계란반숙은몇분삶아야해"
    assert (
        normalize_text("계란  반숙은, 몇 분 삶아야 해?!", ignore_spaces=False)
        == "계란 반숙은 몇 분 삶아야 해"
    )


def test_edit_distance_basic_cases() -> None:
    assert edit_distance("김치찌개", "김치찌개") == 0
    assert edit_distance("김치찌개", "된장찌개") == 2
    assert edit_distance("반숙", "계란반숙") == 2
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3


def test_score_utterance_ignores_punctuation_and_spacing() -> None:
    sample = SttSample(id="q-01", reference="계란 반숙은 몇 분 삶아야 해?", condition="quiet")
    result = score_utterance(sample, "계란반숙은 몇분 삶아야 해")
    assert result.edits == 0
    assert result.cer == 0.0

    spaced = score_utterance(sample, "계란반숙은 몇분 삶아야 해", ignore_spaces=False)
    assert spaced.edits == 2
    assert spaced.cer > 0.0


def test_score_stt_aggregates_overall_and_by_condition() -> None:
    samples = [
        SttSample(id="q-01", reference="계란 반숙", condition="quiet"),  # 4 chars
        SttSample(id="q-02", reference="김치 찌개", condition="kitchen_noise"),  # 4 chars
        SttSample(id="q-03", reference="락스 세제", condition="fast"),  # 4 chars
    ]
    hyps = [
        SttHypothesis(id="q-01", hypothesis="계란 반숙"),  # 0 edits
        SttHypothesis(id="q-02", hypothesis="김치 찌게"),  # 1 edit
        SttHypothesis(id="q-03", hypothesis="락스"),  # 2 edits
    ]

    report = score_stt(samples, hyps)
    assert report.total == 3
    assert report.ref_length == 12
    assert report.edits == 3
    assert report.cer == pytest.approx(0.25)
    assert report.missing == []
    assert report.by_condition["quiet"].cer == 0.0
    assert report.by_condition["kitchen_noise"].cer == pytest.approx(0.25)
    assert report.by_condition["fast"].cer == pytest.approx(0.5)


def test_score_stt_tracks_missing_and_rejects_unknown_id() -> None:
    samples = [SttSample(id="q-01", reference="안녕")]
    report = score_stt(samples, [])
    assert report.missing == ["q-01"]
    assert report.cer == 1.0

    with pytest.raises(ValueError, match="unknown-1"):
        score_stt(samples, [SttHypothesis(id="unknown-1", hypothesis="안녕")])


def test_transcribe_manifest_reads_relative_audio(tmp_path: Path) -> None:
    audio_file = tmp_path / "rec" / "q-01.m4a"
    audio_file.parent.mkdir()
    audio_file.write_bytes(b"fake-m4a")
    samples = [SttSample(id="q-01", reference="테스트", audio="rec/q-01.m4a")]

    seen: list[tuple[bytes, str]] = []

    def fake_transcribe(data: bytes, ct: str) -> str:
        seen.append((data, ct))
        return "테스트"

    hyps = transcribe_manifest(samples, base_dir=tmp_path, transcribe_fn=fake_transcribe)
    assert hyps == [SttHypothesis(id="q-01", hypothesis="테스트")]
    assert seen == [(b"fake-m4a", "audio/mp4")]
    assert audio_content_type(Path("clip.wav")) == "audio/wav"


def test_cli_score_reads_jsonl_and_writes_report(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    hyps = tmp_path / "hyps.jsonl"
    out = tmp_path / "report.json"

    manifest.write_text(
        json.dumps({"id": "q-01", "reference": "계란 반숙", "condition": "quiet"}) + "\n",
        encoding="utf-8",
    )
    hyps.write_text(
        json.dumps({"id": "q-01", "hypothesis": "계란 반숙"}) + "\n",
        encoding="utf-8",
    )

    assert load_manifest(manifest)[0].id == "q-01"
    assert load_hypotheses(hyps)[0].hypothesis == "계란 반숙"
    assert main(["score", str(manifest), str(hyps), "--out", str(out)]) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["cer"] == 0.0
    assert saved["total"] == 1


def test_cli_run_skips_cleanly_without_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "q-01", "reference": "계란 반숙", "audio": "a.wav"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

    assert main(["run", str(manifest)]) == 0
    assert "SKIP:" in capsys.readouterr().out
