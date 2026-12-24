# 음성 청취·지연 테스트 측정 절차 (AI-04·06)

[ADR 0003 §6](../adr/0003-voice-provider-and-realtime-call.md#6-구현-전에-청취측정으로-확인할-것)과 이슈 #51의 실측 절차를 정리한다.
잠정 기본값(ElevenLabs Scribe / Flash v2.5·v3, 파이프라인 통화, p95 1.5초)을 유지할지 바꿀지는 이 절차의 실측 결과로 결정한다.

## 사전 준비

1. **환경 변수**: `.env`에 필요한 키를 채운다. 키가 없으면 각 스크립트는 오류 대신 `SKIP:` 메시지를 출력하고 종료 코드 `0`으로 빠져나간다.
   - STT·TTS 샘플 생성: `ELEVENLABS_API_KEY`
   - 통화 지연 측정: `CALL_TICKET_SECRET` (로컬 서버 대상일 때는 `ELEVENLABS_API_KEY`, `ANTHROPIC_API_KEY`도 필요)
2. **녹음 파일 형식**: `/v1/calls` 지연 측정과 STT 비교를 같은 녹음으로 돌리려면 **PCM 16비트 리틀엔디언, 16kHz, 모노 WAV**로 녹음한다.
   ```bash
   ffmpeg -i input.m4a -ac 1 -ar 16000 -sample_fmt s16 output.wav
   ```
3. **데이터 학습 제외 확인**: 사용자·참여자 음성을 ElevenLabs로 보내기 전에 계정 설정(`Data use`)에서 학습 opt-out이 켜져 있는지 확인한다 (ADR 0003 §3).

---

## 1. STT 한국어 CER 측정 (`evals.stt_cer`)

### 1-1. 녹음 조건 및 매니페스트 작성

생활 질문(요리·세탁·청소·주거·장보기 어휘 포함)을 아래 세 조건으로 녹음한다.

- `quiet`: 조용한 실내, 보통 속도
- `kitchen_noise`: 주방 소음(후드·물소리·끓는 소리) 환경
- `fast`: 빠른 말투

정답 전사와 오디오 경로를 `manifest.jsonl`에 한 줄씩 적는다.

```json
{"id": "q-01", "reference": "계란 반숙은 몇 분 삶아야 해?", "condition": "quiet", "audio": "recordings/q-01.wav"}
{"id": "q-02", "reference": "흰 티셔츠에 김치 국물이 묻었을 때 어떻게 지워?", "condition": "kitchen_noise", "audio": "recordings/q-02.wav"}
{"id": "q-03", "reference": "프라이팬 기름에 불이 붙었어 어떻게 해?", "condition": "fast", "audio": "recordings/q-03.wav"}
```

### 1-2. ElevenLabs Scribe 실행 및 채점

```bash
uv run python -m evals.stt_cer run manifest.jsonl \
  --save-hypotheses out/elevenlabs_hyp.jsonl \
  --out out/elevenlabs_cer.json \
  --verbose
```

### 1-3. 도전자 제공자(CLOVA Speech, RTZR, `gpt-4o-transcribe`) 채점

각 제공자 API나 콘솔에서 얻은 전사 결과를 아래 형식의 JSONL(`{"id", "hypothesis"}`)로 정리한 뒤 같은 `manifest.jsonl`로 채점한다.

```bash
uv run python -m evals.stt_cer score manifest.jsonl out/clova_hyp.jsonl --out out/clova_cer.json
uv run python -m evals.stt_cer score manifest.jsonl out/rtzr_hyp.jsonl --out out/rtzr_cer.json
uv run python -m evals.stt_cer score manifest.jsonl out/openai_hyp.jsonl --out out/openai_cer.json
```

- 기본값은 문장부호와 공백을 무시한 문자 오류율(CER)이다. 띄어쓰기까지 함께 보려면 `--keep-spaces`를 붙인다.
- 결과 JSON에는 전체 micro-averaged CER과 `by_condition`(`quiet`, `kitchen_noise`, `fast`)별 CER이 기록된다.

---

## 2. TTS 블라인드 청취 테스트 (`evals.tts_samples`)

### 2-1. 대표 답변 20개 × 안내 스타일 4종 (총 80건)

`evals/tts_texts.jsonl`에 요리·세탁·청소·주거·장보기·일정·안내 영역의 대표 답변 20개 × 안내 스타일 4종(`gentle`, `thorough`, `cheerful`, `practical`) = 80건이 들어 있다.
숫자·단위·날짜 읽기 항목("6분 30초", "500ml", "2큰술", "180도", "11월 3일", "2026년 3월 15일 오전 9시 30분" 등)은 `tags`(`number`, `unit`, `date`)로 표시되어 있다.

### 2-2. 샘플 생성

```bash
# AI-04(품질 우선) 후보: ElevenLabs v3
uv run python -m evals.tts_samples out/tts_elevenlabs_v3 --model eleven_v3 --blind --seed 42

# AI-06(통화 저지연) 후보: ElevenLabs Flash v2.5
uv run python -m evals.tts_samples out/tts_elevenlabs_flash --model eleven_flash_v2_5 --blind --seed 42

# Typecast · Google Chirp 3 HD 비교용 동일 텍스트 CSV 내보내기 (키 불필요)
uv run python -m evals.tts_samples out/tts_texts --export-only
```

- `--blind`를 붙이면 파일명이 `clip_001.mp3`~`clip_080.mp3`로 무작위 섞이고, 정답 매핑은 `blind_key.csv`와 `manifest.json`에 따로 저장된다.
- Typecast와 Google Chirp 3 HD도 `texts_export.csv`의 같은 80문장으로 음성을 생성해 같은 블라인드 풀에 합친다.

### 2-3. 청취 평가 기준 (사람 진행)

참여자에게 제공자·모델명을 가린 채 클립을 들려주고 아래 항목을 기록한다.

1. **자연스러움 (MOS 1~5점)**: 억양, 끊어 읽기, 기계음 여부
2. **안내 스타일 적합성 (1~5점)**: `gentle`·`thorough`·`cheerful`·`practical` 말투가 어색하지 않은지
3. **숫자·단위·날짜 오독 여부 (Pass/Fail)**: `tags`에 `number`·`unit`·`date`가 있는 항목을 별도로 집계

---

## 3. 통화 응답 지연 p50/p95 측정 (`evals.call_latency`)

### 3-1. 파이프라인(`/v1/calls`) 측정

모바일 LTE 테더링(또는 대상 네트워크) 환경에서 실행한다.

```bash
uv run python -m evals.call_latency recordings/ \
  --url wss://<ai-service-host>/v1/calls \
  --style gentle \
  --runs 3 \
  --target-p95-ms 1500 \
  --out out/call_latency_pipeline.json
```

스크립트가 측정하는 두 지표:

- **왕복 지연 (`round_trip`)**: 마지막 발화 오디오 프레임 전송 시점 → 첫 AI 응답 오디오 프레임 수신 시점 (STT VAD 확정 대기 + 네트워크 + LLM + TTS 포함). ADR 0003 §6-3의 잠정 목표 **p95 ≤ 1,500ms** 기준이다.
- **서버 지연 (`server`)**: 서버가 `Latency` 메시지로 보내는 `sttFinalToFirstAudioMs` (STT 확정 → 첫 TTS 오디오 전송. AI가 말하는 중에 확정된 발화는 앞 답변의 재생이 끝난 때부터). 왕복 지연에서 이 값을 빼면 STT VAD 확정과 네트워크 왕복 비중을 분리해 볼 수 있다.

서버 지연은 로그에서 단계별로 나눠 본다. 값은 모두 STT 확정부터 잰 누적 ms다. 이웃한 두 값의 차이가 그 단계에 걸린 시간이고, 전체에서 `합성시작`을 빼면 TTS 첫 조각까지의 시간이다. 말한 내용은 남기지 않는다.

```text
통화 턴 지연 sid=<통화> <전체>ms 검색=<ms> 첫글자=<ms> 첫문장=<ms> 합성시작=<ms> 대기=<ms> 미리시작=<ms> 버림=<개> 부분간격=<ms> 부분뒤확정=<ms>
```

`대기`부터는 미리 만든 답(#218)과 STT의 부분 전사를 나타낸다.

- `대기`: STT 확정부터 답하기로 정할 때까지 기다린 시간. 말 끝 판단과 보류가 들어간다. 침묵 상한으로 풀린 턴은 `CALL_BARGE_IN`이 꺼져 있으면 미리 만든 답을 늦추는 시간도 들어간다. 사용자가 말하는 중이라 첫 소리를 미룬 시간은 여기에 없고 전체에 들어간다. 확정 전에 지난 침묵(판단 켬 0.4초, 끔 1.5초)은 들어가지 않는다.
- `미리시작`: 이어 쓴 답을 만들기 시작한 시각. 확정 전사가 오면 시작하므로 0에 가깝다. 미리 만든 답을 쓰지 않았으면 이 항목이 없다.
- `버림`: 이 턴에서 만들다 버린 답의 수. 0이고 `미리시작`도 없으면 미리 만들지 않은 턴이다.
- `부분간격`: 부분 전사가 온 간격 가운데 가장 긴 것. 여러 번 나눠 확정된 턴은 모두 본다. 확정과 다음 말 사이의 쉼은 세지 않는다. 0이면 확정마다 부분 전사가 하나뿐이었다.
- `부분뒤확정`: 마지막 부분 전사부터 마지막 확정까지. 부분 전사가 없었으면 두 항목이 없다. 전사가 비어 있는 것은 세지 않는다.

이어 쓴 턴의 `검색`, `첫글자`, `첫문장`은 이미 만들어 둔 것을 읽은 시각이라 `대기`와 비슷하다. 말 끝 판단의 시간과 확률은 `말 끝 판단` 줄에, 말로 시킨 일의 시간은 `통화 명령` 줄에 따로 나온다([읽는 법](call-actions.md)).

#### 앱의 기록을 찾을 때 늘어나는 시간 (#241, 계산)

실제 통화에서 재지 않았다. 티켓 `canLookup`이 없으면 0이다. 기록은 지식 검색과 함께 찾으므로 첫 소리는 `max(0, 찾는 시간 - 검색 시간)`만큼 늦어진다. 검색은 중앙값 165ms(#218)로 보았다. 미리 만드는 답(`CALL_EARLY_ANSWER`)을 켜도 끄도 같다.

| 찾는 시간 | 함께 찾을 때 (지금) | 검색 뒤에 찾는다면 |
|---|---|---|
| 50ms | 0ms | 50ms |
| 165ms | 0ms | 165ms |
| 500ms | 335ms | 500ms |
| 1,000ms (상한, 실패 포함) | 835ms | 1,000ms |

server가 찾는 데 걸리는 시간은 재지 않았다. `통화 기록 찾기 <ms>ms <찾음|없음|HTTP 코드|오류 종류>`가 말마다 나온다. 이 값의 p95가 검색 시간보다 길면 그 차이만큼 첫 소리가 늦어진 것이다. `TimeoutError`가 잦으면 모든 말이 약 0.8초씩 늦어지므로 server의 `AI_RECORDS_ENABLED`를 끈다.

```bash
docker compose logs --since 24h ai | grep -E '통화 기록 찾기|통화 턴 지연'
```

### 3-2. `gemini-4-live` 비교

같은 네트워크 환경과 같은 녹음 세트로 `gemini-4-live`의 발화 끝 → 첫 응답 오디오 p50/p95를 재어 파이프라인 결과와 나란히 비교한다.

### 3-3. 말 끝 판단 시간 고르기 (`CALL_STT_SILENCE_SECS`)

실시간 STT는 이 시간만큼 침묵이 이어지면 발화를 확정한다. 이 대기는 `sttFinalToFirstAudioMs`에 들어가지 않으므로 **왕복 지연**(`round_trip`)으로 비교한다.

| 항목 | 값 |
|---|---|
| ElevenLabs 파라미터 | `vad_silence_threshold_secs` |
| 범위 | 0.192~3.0초 |
| 제공자 기본값 | 1.5초. `CALL_STT_SILENCE_SECS`를 비우면 파라미터를 보내지 않는다 |
| 문서 | [Transcripts and commit strategies](https://elevenlabs.io/docs/eleven-api/guides/how-to/speech-to-text/realtime/transcripts-and-commit-strategies), [Realtime API](https://elevenlabs.io/docs/api-reference/speech-to-text/v-1-speech-to-text-realtime) |

기본값 1.5초는 문서의 turn prediction 표에 적힌 값이다. 같은 문서는 VAD 파라미터가 두 방식에 똑같이 적용된다고 설명한다. 실제 값은 설정을 비우고 연결했을 때 오는 `session_started` 메시지의 `config.vad_silence_threshold_secs`로 확인한다.

**후보**: 비움(기준), `1.2`, `1.0`, `0.8`, `0.6`. 아직 재지 않은 후보이고 권장값이 아니다.

1. 녹음을 두 묶음 준비한다. `recordings/normal/`은 보통 속도, `recordings/slow/`는 문장 중간에 0.5~1.5초 쉬는 느린 발화다. 한국어·영어·일본어를 모두 넣는다.
2. 후보마다 서버를 다시 띄우고 같은 녹음을 돌린다. `--silence-ms`는 후보보다 길어야 발화가 확정된다. 기본값 1500은 제공자 기본값과 같아 모자랄 수 있으므로 3500을 쓴다.
   ```bash
   CALL_STT_SILENCE_SECS=1.0 uv run uvicorn app.main:app
   uv run python -m evals.call_latency recordings/normal/ --runs 3 --silence-ms 3500 --out out/call_latency_1.0.json
   ```
3. 느린 발화는 실기기 통화로 들려주고 **말 끊김 비율**(한 문장이 두 번 이상으로 확정된 발화 / 전체 느린 발화)을 센다. `evals.call_latency`는 말 끊김을 재지 않는다.
4. 말 끊김 비율이 기준(비움)보다 늘지 않는 후보 가운데 왕복 지연 p95가 가장 낮은 값을 고른다. 없으면 비워 둔다.

`evals.call_latency`는 턴마다 새 통화를 열지만 AI Hub 연결은 서버 프로세스 단위로 재사용한다. 서버를 띄운 뒤 첫 턴은 새 연결 비용이 들어가므로 비교에서 뺀다.

---

## 4. 수동 확인 항목 (사람 진행)

자동화 스크립트로 재기 어려운 아래 항목은 실제 통화 테스트 세션에서 함께 기록한다.

| 항목 | 확인 방법 | 기록할 값 |
|---|---|---|
| 끼어들기 멈춤 시간 | AI 발화 중 사용자가 말하기 시작한 시점 → AI 음성이 멈추는 시점(영상/녹음 타임스탬프) | 중앙값·최대값(ms) |
| 오중단 비율 | AI 발화 중 맞장구("응", "어")나 스피커 반향으로 잘못 끊긴 횟수 / 전체 발화 턴 | 오중단율(%) |
| AI 통화 인지 여부 | 시작 안내("안녕하세요, 엄빠 AI예요…") 청취 후 참여자 설문 | 인지율(%) |
| 문장 가드 공백 | 문장 단위 금지 표현 검사·대체 시 말 사이에 어색한 멈춤이 느껴지는지 | 관찰 메모 |
| 분당 비용 실측 | 테스트 통화의 AI 발화 글자 수와 Claude 입력·출력 토큰 수 기록 | 1분당 환산 단가($) |

---

## 5. 결과 반영 기준

- 측정 결과로 [ADR 0003](../adr/0003-voice-provider-and-realtime-call.md)의 잠정값(ElevenLabs 기본값, 파이프라인 구조, p95 1.5초 목표)을 유지하면 이슈 #51에 실측 표를 남기고 닫는다.
- 제공자를 바꾸거나 `gemini-4-live`로 전환해야 하면 `docs/adr/`에 새 ADR을 작성하고 ADR 0003 상태를 `Superseded by`로 갱신한다.
