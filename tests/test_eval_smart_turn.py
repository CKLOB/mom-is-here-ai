import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evals.smart_turn import Clip, fit_silence, format_clips, load_labels, pick, score_clips
from evals.smart_turn_speed import RATE, WINDOW, check_sha256, fit_window


def _tone(ms: int, level: float = 0.5) -> np.ndarray[Any, np.dtype[np.float32]]:
    t = np.arange(ms * RATE // 1000) / RATE
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _silence(ms: int) -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.zeros(ms * RATE // 1000, dtype=np.float32)


# --- 자르기·채우기 ---


def test_window_keeps_the_end_of_long_audio() -> None:
    audio = np.arange(WINDOW + 10, dtype=np.float32)
    fitted = fit_window(audio)
    assert len(fitted) == WINDOW
    assert (fitted[0], fitted[-1]) == (10, WINDOW + 9)


def test_window_pads_the_front_of_short_audio_with_zeros() -> None:
    fitted = fit_window(np.ones(3, dtype=np.float32))
    assert len(fitted) == WINDOW
    assert fitted[-3:].tolist() == [1, 1, 1]
    assert not fitted[:-3].any()
    assert fitted.dtype == np.float32


def test_window_leaves_exact_length_alone() -> None:
    audio = np.arange(WINDOW, dtype=np.float32)
    assert np.array_equal(fit_window(audio), audio)


# --- 끝 침묵 맞추기 ---


@pytest.mark.parametrize("existing_ms", [0, 100, 400, 1000])
def test_silence_is_cut_or_padded_to_the_target(existing_ms: int) -> None:
    speech = _tone(1000)
    fitted = fit_silence(np.concatenate([speech, _silence(existing_ms)]), 400)
    # 말 끝은 10ms 단위로 찾는다
    assert len(fitted) == pytest.approx(len(speech) + 400 * RATE // 1000, abs=RATE // 100)
    assert np.array_equal(fitted[: len(speech)], speech)


def test_silence_ignores_quiet_background_noise_but_keeps_pauses_inside_speech() -> None:
    rng = np.random.default_rng(120)
    noise = (0.001 * rng.standard_normal(RATE)).astype(np.float32)
    audio = np.concatenate([_tone(500), _silence(700), _tone(500), noise])
    assert len(fit_silence(audio, 200)) == pytest.approx(1900 * RATE // 1000, abs=RATE // 100)


def test_silent_audio_is_rejected() -> None:
    with pytest.raises(ValueError, match="소리"):
        fit_silence(_silence(500), 200)


# --- 표본 뽑기 ---


def test_pick_takes_first_ids_of_each_label_and_voice_regardless_of_input_order() -> None:
    rows = [
        {"id": f"{i:02}", "endpoint_bool": i % 2 == 0, "synthetic": i % 3 == 0} for i in range(24)
    ]
    picked = [r["id"] for r in pick(rows, 2)]
    assert picked == ["00", "01", "02", "03", "04", "05", "06", "09"]
    assert [r["id"] for r in pick(rows[::-1], 2)] == picked


def test_pick_counts_a_repeated_row_once() -> None:
    row = {"id": "a", "endpoint_bool": True, "synthetic": True}
    assert pick([row, row], 5) == [row]


# --- 모델 파일 ---


def test_model_with_another_hash_is_rejected() -> None:
    check_sha256(b"model", hashlib.sha256(b"model").hexdigest())
    with pytest.raises(ValueError, match="SHA-256"):
        check_sha256(b"other", hashlib.sha256(b"model").hexdigest())


# --- 채점 ---


def test_clips_use_the_shared_cut_and_wait_scores_per_group() -> None:
    clips = [
        Clip("a", "ko", True, True, "d", midfiller=False, endfiller=False),
        Clip("b", "ko", False, True, "d", midfiller=True, endfiller=True),
        Clip("c", "en", False, False, "h", midfiller=None, endfiller=None),
    ]
    groups = score_clips(clips, [0.9, 0.8, 0.1], 0.5)
    ko = groups["언어", "ko"]
    assert (ko.answered, ko.accuracy, ko.cut_rate, ko.wait_rate) == (2, 0.5, 1.0, 0.0)
    assert groups["목소리", "en 사람"].cut_rate == 0.0
    assert groups["endfiller", "ko 있음"].cut_rate == 1.0
    # 표시가 없는 음성은 '없음'으로 세지 않는다
    assert groups["midfiller", "en 표시 없음"].answered == 1
    assert "| 언어 | ko | 2 | 50.0% | 100.0% | 0.0% |" in format_clips(
        clips, {"원본": [0.9, 0.8, 0.1]}, 0.5
    )


# --- 직접 녹음 ---


def test_labels_are_read_and_missing_recordings_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "labels.csv").write_text(
        "file,language,finished\n01.wav,ko,true\n02.wav,ja,false\n03.wav,en,true\n"
    )
    for name in ("01.wav", "02.wav"):
        (tmp_path / name).touch()
    clips = load_labels(tmp_path)
    assert [(c.id, c.language, c.finished) for c in clips] == [
        ("01.wav", "ko", True),
        ("02.wav", "ja", False),
    ]


@pytest.mark.parametrize("line", ["01.wav,ko,maybe", "01.wav,kr,true", "../01.wav,ko,true"])
def test_bad_label_is_an_error(tmp_path: Path, line: str) -> None:
    (tmp_path / "01.wav").touch()
    (tmp_path / "labels.csv").write_text(f"file,language,finished\n{line}\n")
    with pytest.raises(ValueError, match="labels.csv"):
        load_labels(tmp_path)


def test_shipped_label_list_has_fifteen_of_each() -> None:
    lines = Path("evals/recordings/labels.csv").read_text(encoding="utf-8").splitlines()[1:]
    assert len(lines) == 30
    assert sum(line.endswith(",true") for line in lines) == 15
