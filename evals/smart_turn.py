"""목소리로 말 끝을 판단하는 Smart Turn v3.2의 정확도 시험 (#120).

공개 시험 음성(CC BY 4.0)의 언어별 표본이나 직접 녹음한 WAV로
정확도·말 끊김·더 기다림을 잰다. 채점은 evals.turn_end와 같다.
통화 코드는 쓰지 않는다. 실행 명령과 결과: docs/bench/smart-turn.md
"""

import argparse
import csv
import importlib
import io
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from typing import Any, get_args

import httpx
import numpy as np

from app.language import Language
from evals.smart_turn_speed import RATE, Audio, SmartTurn, fetch_model
from evals.turn_end import _SCORE_HEAD, THRESHOLDS, Case, Outcome, Score, _cells, _table, score

DATASET = "pipecat-ai/smart-turn-data-v3.2-test"
DATASET_REVISION = "dfc179241fee65b0efe81ca37786f41ce26f38ec"
_FILTER_URL = "https://datasets-server.huggingface.co/filter"
_PAGE = 100

LANGUAGES: dict[str, Language] = {"kor": "ko", "jpn": "ja", "eng": "en"}
# 언어마다 (끝남 여부, 합성 여부) 칸 하나에서 뽑는 최대 개수. 한국어는 있는 것을 모두 쓴다
PER_CELL = {"kor": 500, "jpn": 200, "eng": 200}

SILENCES_MS = (200, 400, 600)
RAW = "원본"
_FRAME = RATE // 100
# 가장 큰 10ms보다 이만큼 작으면 침묵으로 본다
# ponytail: 소리 크기만 본다. 배경 소음이 크면 말 끝을 늦게 잡는다. 필요하면 VAD로 바꾼다
_SILENCE_DB = 35


@dataclass(frozen=True)
class Clip:
    id: str
    language: Language
    finished: bool
    synthetic: bool
    dataset: str
    # 데이터에 표시가 없으면 None
    midfiller: bool | None = None
    endfiller: bool | None = None


# --- 음성 다듬기 ---


def _speech_end(audio: Audio) -> int:
    frames = audio[: len(audio) // _FRAME * _FRAME].reshape(-1, _FRAME)
    level = np.sqrt((frames**2).mean(axis=1))
    if not level.any():
        raise ValueError("소리가 없는 음성입니다")
    loud = np.flatnonzero(level > level.max() * 10 ** (-_SILENCE_DB / 20))
    return (int(loud[-1]) + 1) * _FRAME


def fit_silence(audio: Audio, silence_ms: int) -> Audio:
    """말 끝 뒤의 침묵을 silence_ms로 맞춘다. 길면 자르고 모자라면 0으로 채운다."""
    end = _speech_end(audio) + silence_ms * RATE // 1000
    return np.pad(audio[:end], (0, max(0, end - len(audio))))


# --- 공개 시험 음성 ---


def pick(rows: Sequence[dict[str, Any]], per_cell: int) -> list[dict[str, Any]]:
    """(끝남, 합성) 칸마다 id 순으로 앞에서 per_cell개를 뽑는다. id는 무작위 UUID다."""
    taken: Counter[tuple[bool, bool]] = Counter()
    picked = []
    for _, row in sorted({r["id"]: r for r in rows}.items()):
        cell = (row["endpoint_bool"], row["synthetic"])
        if taken[cell] < per_cell:
            taken[cell] += 1
            picked.append(row)
    return picked


def _get(client: httpx.Client, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
    for wait in (2, 5, 10):
        try:
            return client.get(url, params=params).raise_for_status()
        except httpx.HTTPError as error:
            print(f"다시 시도: {type(error).__name__}", file=sys.stderr)
            time.sleep(wait)
    return client.get(url, params=params).raise_for_status()


def _save_audio(client: httpx.Client, folder: Path, row: dict[str, Any]) -> None:
    path = folder / f"{row['id']}.flac"
    if not path.exists():
        path.write_bytes(_get(client, row["audio"][0]["src"]).content)


def _fetch_cell(
    client: httpx.Client, folder: Path, language: str, finished: bool, synthetic: bool
) -> tuple[int, list[dict[str, Any]]]:
    """한 칸의 전체 개수와 표본의 행을 돌려주고 음성은 폴더에 둔다."""
    where = (
        f'"language"=\'{language}\' AND "endpoint_bool"={str(finished).lower()} '
        f'AND "synthetic"={str(synthetic).lower()}'
    )
    rows: list[dict[str, Any]] = []
    total = 0
    for offset in range(0, PER_CELL[language], _PAGE):
        page = _get(
            client,
            _FILTER_URL,
            {"dataset": DATASET, "config": "default", "split": "train", "where": where}
            | {"orderby": '"id"', "offset": offset, "length": _PAGE},
        )
        if page.headers["x-revision"] != DATASET_REVISION:
            raise ValueError("데이터 리비전이 바뀌었습니다")
        body = page.json()
        total = body["num_rows_total"]
        # 음성 주소는 곧 만료되므로 쪽마다 바로 받는다
        page_rows = [item["row"] for item in body["rows"]]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda row: _save_audio(client, folder, row), page_rows))
        rows += page_rows
        if offset + _PAGE >= total:
            break
    return total, rows


def fetch_clips(folder: Path) -> list[Clip]:
    cells = [(lang, f, s) for lang in LANGUAGES for f in (True, False) for s in (True, False)]
    with httpx.Client(timeout=60) as client, ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda c: _fetch_cell(client, folder, *c), cells))
    rows_by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    table = []
    for (language, finished, synthetic), (total, rows) in zip(cells, results, strict=True):
        rows_by_language[language] += rows
        voice, label = "합성" if synthetic else "사람", "끝남" if finished else "덜 끝남"
        count = len(pick(rows, PER_CELL[language]))
        table.append(f"{LANGUAGES[language]} | {voice} | {label} | {total} | {count}")
    print("## 표본\n")
    print(_table("언어 | 목소리 | 정답 | 데이터 전체 | 뽑은 수", table) + "\n")
    return [
        Clip(
            r["id"],
            LANGUAGES[language],
            r["endpoint_bool"],
            r["synthetic"],
            r["dataset"],
            r["midfiller"],
            r["endfiller"],
        )
        for language, rows in rows_by_language.items()
        for r in pick(rows, PER_CELL[language])
    ]


# --- 직접 녹음 ---


def load_labels(folder: Path) -> list[Clip]:
    """labels.csv(file, language, finished)를 읽는다. 아직 녹음하지 않은 파일은 건너뛴다."""
    clips = []
    languages: dict[str, Language] = {name: name for name in get_args(Language)}
    with (folder / "labels.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name, language, finished = row["file"], row["language"], row["finished"]
            if (
                Path(name).name != name
                or language not in languages
                or finished not in ("true", "false")
            ):
                raise ValueError(f"labels.csv의 값이 잘못되었습니다: {row}")
            if (folder / name).exists():
                clips.append(Clip(name, languages[language], finished == "true", False, "녹음"))
            else:
                print(f"SKIP: {name}이 없습니다.")
    return clips


# --- 판정과 출력 ---


def _read(path: Path) -> Audio:
    soundfile: Any = importlib.import_module("soundfile")
    audio, rate = soundfile.read(io.BytesIO(path.read_bytes()), dtype="float32", always_2d=True)
    if rate != RATE or audio.shape[1] != 1:
        raise ValueError(f"{path.name}: 16kHz 모노가 아닙니다. 문서의 변환 명령을 쓰세요")
    mono: Audio = audio[:, 0]
    return mono


_load = cache(SmartTurn)


def _judge_file(model: Path, path: Path) -> list[float]:
    turn = _load(model, 1)
    audio = _read(path)
    return [turn.probability(a) for a in (audio, *(fit_silence(audio, s) for s in SILENCES_MS))]


def judge(model: Path, paths: Sequence[Path]) -> dict[str, list[float]]:
    """조건(원본, 끝 침묵 길이)마다 끝났을 확률을 paths 순서로 돌려준다."""
    # 여기서는 시간을 재지 않으므로 여러 음성을 함께 돌린다
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        rows = list(pool.map(partial(_judge_file, model), paths, chunksize=20))
    names = [RAW, *(f"{s}ms" for s in SILENCES_MS)]
    return {name: [row[i] for row in rows] for i, name in enumerate(names)}


def _outcomes(clips: Sequence[Clip], probabilities: Sequence[float]) -> list[Outcome]:
    return [
        Outcome(
            Case(id=c.id, language=c.language, text="", finished=c.finished, tags=[]), p, 0.0, False
        )
        for c, p in zip(clips, probabilities, strict=True)
    ]


def score_clips(
    clips: Sequence[Clip], probabilities: Sequence[float], threshold: float
) -> dict[tuple[str, str], Score]:
    marks = {True: "있음", False: "없음", None: "표시 없음"}
    groups: dict[tuple[str, str], list[Outcome]] = defaultdict(list)
    for clip, outcome in zip(clips, _outcomes(clips, probabilities), strict=True):
        for kind, value in (
            ("언어", ""),
            ("목소리", " 합성" if clip.synthetic else " 사람"),
            ("midfiller", f" {marks[clip.midfiller]}"),
            ("endfiller", f" {marks[clip.endfiller]}"),
            ("출처", f" {clip.dataset}"),
        ):
            groups[kind, clip.language + value].append(outcome)
    return {key: score(group, threshold) for key, group in sorted(groups.items())}


def format_clips(
    clips: Sequence[Clip], results: Mapping[str, Sequence[float]], threshold: float
) -> str:
    parts = []
    for name, probabilities in results.items():
        rows = [
            f"{kind} | {value} | {_cells(s)}"
            for (kind, value), s in score_clips(clips, probabilities, threshold).items()
        ]
        parts += [
            f"## 끝 침묵 {name}, 문턱값 {threshold}",
            _table(f"구분 | 값 | {_SCORE_HEAD}", rows),
        ]
    rows = [
        f"{language} | {name} | {t} | {_cells(score(group, t))}"
        for language in dict.fromkeys(c.language for c in clips)
        for name, probabilities in results.items()
        for group in [[o for o in _outcomes(clips, probabilities) if o.case.language == language]]
        for t in THRESHOLDS
    ]
    parts += ["## 문턱값별", _table(f"언어 | 끝 침묵 | 문턱값 | {_SCORE_HEAD}", rows)]
    return "\n\n".join(parts)


def _write_csv(path: Path, clips: Sequence[Clip], results: Mapping[str, Sequence[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        fields = ["id", "language", "finished", "synthetic", "dataset", "midfiller", "endfiller"]
        writer.writerow([*fields, *("raw" if name == RAW else name for name in results)])
        for i, clip in enumerate(clips):
            writer.writerow(
                [getattr(clip, f) for f in fields] + [f"{p[i]:.4f}" for p in results.values()]
            )


# --- CLI ---


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smart Turn 정확도 시험 (#120)")
    parser.add_argument("--recordings", type=Path, help="직접 녹음한 WAV와 labels.csv가 있는 폴더")
    parser.add_argument("--threshold", type=float, default=0.5, help="끝났다고 볼 최소 확률")
    parser.add_argument("--data-dir", type=Path, help="받은 파일을 남길 폴더 (기본: 쓰고 지운다)")
    parser.add_argument("--out", type=Path, help="음성마다의 확률을 저장할 CSV 경로")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as temporary:
        folder = args.data_dir or Path(temporary)
        folder.mkdir(parents=True, exist_ok=True)
        model = fetch_model(folder)
        if args.recordings:
            clips = load_labels(args.recordings)
            paths = [args.recordings / c.id for c in clips]
        else:
            clips = fetch_clips(folder)
            paths = [folder / f"{c.id}.flac" for c in clips]
        if not clips:
            print("잴 음성이 없습니다.")
            return 1
        results = judge(model, paths)
    print(format_clips(clips, results, args.threshold))
    if args.out:
        _write_csv(args.out, clips, results)
        print(f"\n결과 저장: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
