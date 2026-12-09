# 0003. 음성 제공자와 실시간 통화 구조

- 상태: 승인
- 날짜: 2026-12-08

## Context

[ADR 0001](0001-ai-stack-and-llm-provider.md)은 STT/TTS/실시간 음성 결정을 미뤘다. [ADR 0002](0002-server-ai-api-contract.md)는 AI-04를 동기 `/v1/voice`(server 경유)로, AI-06을 앱 ↔ AI 직접 WebSocket `/v1/calls`(통화 티켓)로 정했다. 이 ADR은 그 뒤의 제공자와 중계 구조를 정한다.

기획서 요구 ([04](../plan/04-ai-eomppa.md), [07 §03](../plan/07-flow-mvp.md), [08 §03·§04](../plan/08-screens.md)):

- AI-04 (P1): 음성 질문 → 텍스트, 답변 → 기본 합성 음성. 재생 정지, 음성 데이터 관리.
- AI-06 (P1): 실시간 양방향 통화, 음소거·발화 중단·종료. 시작 안내와 화면에서 AI 통화임을 밝힌다. 작업 등록은 사용자 확인 후. 통화 녹음·보관은 기본 비활성.
- AI-05 (P2): 본인 확인과 성인 음성 제공자의 별도 동의. 합성 음성 명시, 철회·삭제, 사칭 방지.
- 통화 검증 지표: 응답 지연, 중단 처리, AI 인지 여부, 생활 질문 해결 만족도.
- 대화 규칙은 이미 코드에 있다: Claude Sonnet 5.5 호출(`app/llm.py`), 안내 스타일과 금지 표현 가드(`app/style.py`), AI 명시 평가(`evals/answers.py`).

### 조사 결과 (2026-12-08 공식 페이지 기준)

| 후보 | 방식 | 한국어 | 끼어들기 | 음성 클로닝 | 데이터 | 가격 |
|---|---|---|---|---|---|---|
| OpenAI `gpt-realtime-2.1` | speech-to-speech | 지원 목록 확인 못 함 | VAD, 중단 개선 언급 | 확인 못 함 | 학습 미사용, 남용 감시 30일, ZDR 신청 가능 | 오디오 1M 토큰당 입력 $32, 출력 $64. 입력 100ms당 1토큰, 출력 50ms당 1토큰 → 분당 입력 $0.0192, 출력 $0.0768 |
| OpenAI `gpt-realtime-2.1-mini` | speech-to-speech | 위와 같음 | 위와 같음 | 확인 못 함 | 위와 같음 | 입력 $10, 출력 $20 → 분당 $0.006 / $0.024 |
| Google `gemini-4-live` | speech-to-speech | `ko` 지원 목록 | VAD가 끼어들기 감지 시 생성 취소, `interrupted` 이벤트 | Voice replication (Tier 3 프로젝트만) | 유료 티어 학습 미사용, 기간 미명시 남용 로그 | 입력 "$0.005/min", 출력 "$0.018/min". 오디오 세션 15분 제한(압축 시 연장), 연결 약 10분, 재개 토큰 |
| ElevenLabs Scribe v2 Realtime + Flash v2.5 | 파이프라인 STT/TTS | 둘 다 `ko` 포함 | 직접 구현 | IVC: 동의 체크만. PVC: 본인 목소리만, 검증 녹음 필수 | 기본 학습 사용, 계정 설정으로 opt-out. ZRM은 일부 엔터프라이즈, 클로닝은 ZRM 제외 | STT 실시간 시간당 $0.22, 배치 $0.20. TTS Flash 1K자당 $0.04, v3·Multilingual v2 $0.08. 모델 지연 Flash 약 75~100ms, Scribe Realtime 약 150ms(네트워크 제외) |
| Typecast | TTS | 지원 | 직접 구현 | Instant cloning API, "검증 가능한 사전 동의" 약관, 증빙 요청 가능, `DELETE /v1/voices/{id}` | 기본 학습 사용, 이메일 opt-out | Lite $15/월 200k 크레딧, 초과 1K당 $0.09. Plus $280/월 4M, 초과 $0.08. 1자 = 1크레딧. 지연 수치 미공개 |
| Naver CLOVA Speech | STT | 스트리밍 `ko` (gRPC, 16kHz PCM, Basic 장문 요금제만) | — | — | 공식 페이지에서 확인 못 함 | 단가 확인 못 함 (콘솔 페이지 비렌더) |
| 리턴제로 RTZR | STT | 스트리밍 지원 | — | — | 데모는 변환 후 폐기 명시, API 정책 확인 못 함 | 시간당 1,000원 (배치·스트리밍) |
| OpenAI `gpt-4o-transcribe` | STT | 확인 못 함 | — | — | OpenAI 정책과 같음 | 분당 $0.006 |
| Google Chirp 3 (STT/TTS) | STT/TTS | `ko-KR` GA | — | Instant custom voice | — | 가격 페이지가 JS 렌더라 확인 못 함 |

출처: [OpenAI pricing](https://developers.openai.com/api/docs/pricing), [OpenAI realtime costs](https://developers.openai.com/api/docs/guides/realtime-costs), [OpenAI data controls](https://developers.openai.com/api/docs/guides/your-data), [Gemini pricing](https://aistudio.google.com/docs/pricing), [Live API capabilities](https://aistudio.google.com/docs/live-api/capabilities), [Live session management](https://aistudio.google.com/docs/live-api/session-management), [Gemini terms](https://aistudio.google.com/docs/terms), [ElevenLabs API pricing](https://elevenlabs.io/pricing/api), [ElevenLabs models](https://elevenlabs.io/docs/overview/models), [ElevenLabs PVC](https://elevenlabs.io/docs/product-guides/voices/voice-cloning/professional-voice-cloning), [ElevenLabs IVC](https://elevenlabs.io/docs/product-guides/voices/voice-cloning/instant-voice-cloning), [ElevenLabs ZRM](https://elevenlabs.io/docs/developers/resources/zero-retention-mode), [ElevenLabs privacy](https://elevenlabs.io/privacy-policy), [Typecast API pricing](https://typecast.ai/pricing/api/), [Typecast API terms](https://help.typecast.ai/en/articles/11872662-typecast-api-terms-of-use), [CLOVA Speech spec](https://guide.ncloud-docs.com/docs/clovaspeech-spec), [RTZR pricing](https://rtzr.ai/pricing), [Chirp 3](https://cloud.google.com/speech-to-text/v2/docs/chirp_3-model). 모두 2026-12-08 열람.

한국어 품질 근거: 중립 기관의 한국어 STT·TTS 비교는 찾지 못했다. 공개 수치는 제공자 자체 주장뿐이고 서로 어긋난다 (예: ElevenLabs 한국어 페이지의 Scribe FLEURS WER 3.1%와 10.7%가 같이 실림, [출처](https://elevenlabs.io/speech-to-text/korean)). 따라서 품질은 아래 청취 테스트로만 정한다.

모델 수명도 짧다. `gpt-realtime-2`는 2027-06-01 종료, Vertex `gemini-live-2.5-flash-native-audio`는 2026-12-13 종료 예정이다.

## Decision

### 1. AI-06 통화는 파이프라인(스트리밍 STT → Claude → 스트리밍 TTS)으로 한다

- 대화 두뇌를 Claude 하나로 유지한다. `/v1/chat`과 같은 시스템 프롬프트 조립(안내 스타일, 페르소나, 승인된 부모 프로필, 지식 검색, "부모가 하지 않은 말을 부모 발언으로 만들지 않는다")을 그대로 쓴다. 통화용으로는 "짧은 구어체, 목록·마크다운 금지" 지시만 덧붙인다.
- 금지 표현 가드(`find_forbidden_expressions`)를 **소리가 나가기 전에** 문장 단위로 돌린다. 통과한 문장만 TTS로 보낸다. 걸린 문장은 버리고 고정 대체 문장을 쓴다.
- AI-05 음색을 TTS 음성 ID 교체만으로 쓸 수 있다.
- 버린 대안:
  - speech-to-speech(`gpt-realtime-2.1`, `gemini-4-live`): 지연과 끼어들기는 기본 제공이고 분당 단가도 낮다. 그러나 두뇌가 다른 LLM으로 바뀐다. 스타일·가드·부모 발언 규칙을 두 모델에 따로 맞춰야 하고, 출력 가드는 소리와 동시에 나오는 전사문에만 걸 수 있다. 동의받은 음색 적용도 제한된다(OpenAI 확인 못 함, Gemini는 Tier 3 한정). Gemini는 15분 세션 제한과 10분 연결 재개도 처리해야 한다.
  - 단, 6절 지연 측정(§6-3)에서 파이프라인이 오너가 정한 목표를 못 맞추면 `gemini-4-live`를 대안으로 다시 평가한다 (분당 단가가 가장 낮고 끼어들기 이벤트가 명확하다).

### 2. 중계 위치와 흐름

```
앱 ──WS(통화 티켓)── AI 서비스 /v1/calls ──WS── STT 제공자
                         │  └─ Claude 스트리밍 (app/llm.py)
                         └────────WS── TTS 제공자
```

- WebSocket 중계는 AI 서비스(FastAPI) 안에서 돈다. ADR 0002 §1의 직접 연결 예외를 그대로 쓴다. 제공자 키는 AI 서비스만 가진다. 앱에 제공자 키나 임시 토큰을 주지 않는다.
- 통화 상태는 연결이 열린 인스턴스의 메모리에만 둔다. 오디오와 전사문은 저장하지 않는다 (08 §04 녹음 기본 비활성, ADR 0002 §3 무상태).
- 통화 맥락 전달: AI는 server를 호출하지 않으므로, server가 통화 맥락 JSON(스타일, 페르소나, 부모 프로필, 최근 대화)을 만들어 앱에 주고 그 SHA-256을 통화 티켓 클레임 `ctxHash`에 넣는다. 앱은 연결 직후 첫 메시지로 맥락을 보내고, AI는 해시가 맞을 때만 통화를 시작한다. ADR 0002 §2 티켓 클레임에 필드 하나를 더하는 하위 호환 변경이다.
- 통화 시작 AI 안내: 사용자 음성을 받기 전에 AI 서비스가 **고정 문구**를 먼저 재생한다. LLM이 만들지 않으므로 빠지지 않는다. 동의받은 음색이면 "합성 음성"임을 함께 말한다. 화면 표시는 앱이 맡는다.
- 끼어들기: AI가 말하는 중에 STT가 사용자 발화를 감지하거나 앱이 발화 중단 제어 메시지를 보내면, AI는 Claude 스트림과 TTS 요청을 취소하고 앱에 `interrupt` 제어 메시지를 보낸다. 앱은 재생 버퍼를 비운다. 대화 기록에는 실제 재생된 부분까지만 남긴다. 반향 제거는 앱(OS 음성 통화 모드)이 맡는다.
- 통화 종료: ADR 0002 §4대로 요약·작업 후보를 마지막 메시지로 보낸다. 작업 등록은 앱이 사용자 확인 후 server에 한다.

### 3. STT/TTS 제공자 (AI-04·06 공통)

- 잠정 기본값: **ElevenLabs** — STT는 Scribe v2 Realtime(통화)·배치(AI-04), TTS는 Flash v2.5(통화)와 v3 계열(AI-04 답변, 품질 우선) 중 청취 테스트로 고른다.
  - 이유: 한 제공자가 한국어 실시간 STT와 저지연 스트리밍 TTS를 모두 공개 가격으로 제공한다. AI-04와 AI-06이 같은 음성을 쓴다. 클로닝과 삭제 API가 있어 AI-05 후보로도 남는다.
  - 조건: 사용자 음성을 보내기 전에 계정 "Data use"에서 학습 opt-out을 켠다. ZRM은 엔터프라이즈 한정이므로 계약 전까지는 생성물 삭제 API로 보관을 줄인다.
- 청취 테스트 도전자: STT는 CLOVA Speech, RTZR, `gpt-4o-transcribe`. TTS는 Typecast, Google Chirp 3 HD. 테스트에서 ElevenLabs보다 확실히 나으면 STT와 TTS를 다른 제공자로 나눠도 된다.
- 코드 구조: ADR 0001 원칙대로 STT 함수 하나, TTS 함수 하나를 한 모듈(`app/voice/`) 뒤에 둔다. 범용 음성 추상화 계층은 만들지 않는다.

### 4. AI-05 음성 클로닝은 보류한다

- P2이고, 지금 후보 중 기획서 요건을 그대로 채우는 곳이 없다. ElevenLabs PVC는 "본인 목소리만" 허용하고 IVC는 동의 체크만 있다. Typecast는 동의 증빙 책임을 호출자에게 둔다. Gemini Voice replication은 Tier 3 한정이다. 두 회사 모두 기본 학습 사용이다.
- P2 착수 전 새 ADR에서 고른다. 그때 확인할 최소 요건:
  1. 본인 확인과 성인 여부, 별도 음성 동의는 server가 기록한다. 제공자 동의 체크로 대신하지 않는다.
  2. API로 음성과 원본 샘플을 함께 삭제할 수 있고, 삭제 완료를 확인할 수 있다.
  3. 음성 데이터 학습 제외를 계약이나 설정으로 보장한다.
  4. 생성 음성 추적(워터마크·생성 이력) 수단이 있다.
  5. 제공자 음성 ID는 server가 저장한다 (ADR 0002 §3).

### 5. 비용 모델

- 파이프라인 통화 1분 = STT(통화 시간 전체 스트리밍, 시간당 $0.22 → 분당 약 $0.0037) + Claude Sonnet 5.5 토큰([Anthropic 가격](https://www.anthropic.com/pricing), prompt caching 적용) + TTS(AI 발화 글자 수 × 1K자당 $0.04).
- speech-to-speech 비교값(통화 1분, 양쪽 1분 발화 가정, 맥락 누적 제외): `gpt-realtime-2.1` $0.096, `gpt-realtime-2.1-mini` $0.030, `gemini-4-live` $0.023.
- AI 발화 글자 수와 Claude 토큰 수는 청취 테스트 대화에서 실측해 분당 비용을 확정한다. 이 ADR에는 추정치를 쓰지 않는다.

### 6. 구현 전에 청취·측정으로 확인할 것

1. STT 한국어 정확도: 우리 생활 질문 녹음(조용한 실내, 주방 소음, 빠른 말, 세탁·요리 어휘)으로 후보별 CER을 잰다.
2. TTS 자연스러움: 대표 답변 20개 × 안내 스타일 4종을 블라인드 청취로 비교한다. 숫자·단위·날짜 읽기("2큰술", "30분", "11월 3일")를 따로 본다.
3. 통화 응답 지연: 사용자 발화 끝 → 첫 AI 음성까지 p50/p95를 모바일 LTE에서 잰다. 파이프라인과 `gemini-4-live`를 같은 조건으로 비교한다.
4. 끼어들기: 사용자가 말을 시작한 뒤 AI 음성이 멈추는 시간, 맞장구("응", "어")나 반향에 의한 오중단 비율.
5. AI 인지 여부: 시작 안내를 들은 사용자가 AI 통화임을 아는지 확인한다 (07 §03 지표).
6. 문장 단위 가드가 말 사이에 어색한 공백을 만드는지 확인한다.

## Consequences

- 쉬워지는 것: 대화 규칙과 평가가 텍스트·음성·통화에서 하나다. 가드가 소리 전에 걸린다. 음성 제공자를 바꿔도 대화 로직은 그대로다.
- 어려워지는 것: 끼어들기, 문장 분할, 스트림 취소를 직접 구현한다. 지연이 STT·LLM·TTS 세 구간의 합이라 speech-to-speech보다 불리할 수 있다. 통화 연결 동안 인스턴스에 상태가 생기므로 배포 시 연결 드레인이 필요하다.
- 개인정보: 음성이 미국 제공자로 나간다. ElevenLabs는 학습 opt-out을 켜야 하고 ZRM은 별도 계약이다. 음성 이용 동의 문구에 제공자와 처리 목적을 반영한다.
- 결정 사항:
  1. 통화 응답 지연 잠정 목표: 사용자 발화 끝 → 첫 AI 음성 p95 1.5초 이하 (모바일 LTE). §6-3 측정 후 오너가 확정하며, 못 맞추면 §1의 gemini-4-live 재평가를 한다.
  2. ElevenLabs 기본 보관 + 학습 opt-out으로 시작한다. ZRM 계약은 출시 조건이 아니다. 사용자 음성을 보내기 전 opt-out 설정을 운영 체크리스트에 둔다.
  3. 청취·지연 테스트는 별도 이슈로 추적하고, 참여자와 일정은 그 이슈에서 오너가 정한다. 구현(AI-04·06)은 테스트를 기다리지 않고 잠정 기본값으로 진행한다.
  4. AI-05 음성 클로닝은 보류한다 (§4).
  5. 통화 티켓 `ctxHash` 클레임을 채택한다. server 레포 반영은 server 팀 몫이다.
- 후속 작업: 청취·지연 테스트 이슈, `app/voice/` STT/TTS 구현(AI-04), `/v1/calls` 중계 구현(AI-06), server 통화 티켓 `ctxHash` 반영, P2 착수 전 클로닝 ADR.
