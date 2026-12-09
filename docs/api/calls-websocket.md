# `/v1/calls` 실시간 통화 WebSocket 규약 (AI-06)

`openapi.json`은 WebSocket을 담지 않는다. 이 문서가 앱·server와의 통화 메시지 계약이다. 결정 배경은 [ADR 0002](../adr/0002-server-ai-api-contract.md) §1·§2·§4·§6, [ADR 0003](../adr/0003-voice-provider-and-realtime-call.md) §2에 있다.

## 연결

- 주소: `wss://<AI 서비스>/v1/calls`
- 헤더: `Authorization: Bearer <통화 티켓>`

## 통화 티켓 (server가 발급)

HS256 JWT. 서명 키는 AI 서비스의 `CALL_TICKET_SECRET`과 같은 값이고, 서비스 토큰과 다른 값이다. 헤더 `alg`는 `HS256`만 받는다.

| 클레임 | 타입 | 뜻 |
|---|---|---|
| `sub` | string | 사용자 ID (내부 가명 ID) |
| `sid` | string | 통화 세션 ID. 로그에 남는다 |
| `jti` | string | 1회용 키. 같은 값은 만료 전까지 한 번만 받는다 |
| `exp` | number | 만료 시각 (Unix 초). 발급 후 60초 |
| `ctxHash` | string | 통화 맥락 메시지 UTF-8 바이트의 SHA-256, 소문자 hex 64자 |
| `voiceId` | string \| null | ElevenLabs 음성 ID. 없으면 기본 합성 음성 |

`ctxHash` 계산: server가 통화 맥락 JSON을 문자열로 직렬화하고, 그 UTF-8 바이트의 SHA-256을 구한다. 앱은 **그 문자열을 바꾸지 않고** 첫 텍스트 메시지로 보낸다. 다시 파싱·직렬화하면 공백·키 순서·이스케이프가 바뀌어 해시가 달라진다. AI는 받은 바이트 그대로 해시한다 (정규화 없음).

## 순서

1. 앱 → AI: 통화 맥락 (텍스트, 연결 후 10초 안). 모양은 `/v1/chat` 요청에서 `message`를 뺀 것이다: `{"history": [...], "style": "gentle", "parentProfile": {...} | null, "familyId": "..." | null}`
2. AI → 앱: 시작 안내 음성 (고정 문구, AI 통화임을 밝힌다. `voiceId`가 있으면 합성 음성임도 밝힌다). 끼어들기로 끊기지 않는다.
3. AI → 앱: `{"type": "listening"}`
4. 앱 → AI: 마이크 오디오 프레임을 계속 보낸다. AI는 발화가 끝나면 답변 음성을 문장 단위로 보낸다.
5. 앱 → AI: `{"type": "end"}` → AI → 앱: `{"type": "summary", ...}` → AI가 코드 1000으로 닫는다.

## 오디오 (바이너리 프레임)

양방향 모두 PCM 16비트 리틀엔디언, 16kHz, 모노. 앱 → AI 프레임은 16000바이트(0.5초) 이하여야 한다. 넘는 프레임은 버린다. 20~100ms 프레임을 권장한다. 앱은 반향 제거(OS 음성 통화 모드)를 켠다.

## 앱 → AI 제어 (텍스트)

| 메시지 | 뜻 |
|---|---|
| `{"type": "mute"}` / `{"type": "unmute"}` | 음소거. 음소거 중 프레임은 무음으로 바꿔 STT에 보낸다 |
| `{"type": "interrupt"}` | AI 발화 중단 (발화 중단 버튼) |
| `{"type": "end"}` | 통화 종료. 요약을 받고 닫힌다 |

모르는 제어 메시지는 무시한다.

## AI → 앱 메시지 (텍스트)

| 메시지 | 뜻 |
|---|---|
| `{"type": "listening"}` | 시작 안내를 다 보냈다 |
| `{"type": "interrupt"}` | AI 발화를 멈췄다. 앱은 재생 버퍼를 비운다. 사용자가 AI 발화 중 말하거나 앱이 `interrupt`를 보내면 온다 |
| `{"type": "latency", "sttFinalToFirstAudioMs": 812}` | 턴마다 한 번. 발화 확정 전사 수신 → 첫 답변 음성 프레임 전송까지 |
| `{"type": "summary", "summary": "...", "taskCandidates": [{"title": "...", "dueHint": "..." \| null}]}` | `end` 뒤 마지막 메시지. 작업 후보는 앱이 사용자 확인 뒤 server에 등록한다. 요약 실패나 사용자 발화 없음이면 빈 값 |
| `{"type": "error", "problem": {Problem Details}}` | 이 뒤 연결이 닫힌다. 닫기 코드는 `4000 + problem.status` |

## 오류

| 상황 | `problem.code` | 닫기 코드 |
|---|---|---|
| 티켓 없음·형식·서명·만료·재사용, AI에 서명 키 미설정 | `UNAUTHORIZED` | 4401 |
| 맥락 해시가 `ctxHash`와 다름 | `CONTEXT_MISMATCH` | 4422 |
| 맥락 JSON 형식 오류, 10초 안에 맥락이 오지 않음 | `INVALID_INPUT` | 4422 |
| STT·TTS·LLM 제공자 장애 | `UPSTREAM_UNAVAILABLE` / `UPSTREAM_TIMEOUT` (`retryable: true`) | 4503 / 4504 |
| 그 밖의 내부 오류 | `INTERNAL_ERROR` | 4500 |

연결이 끊기면(`end` 없이) 요약을 보내지 않는다.

## 녹음·보관

오디오와 전사문은 저장하지 않고 로그에 남기지 않는다. 대화 기록은 연결 동안 메모리에만 있다. 로그에는 `sid`, 오류 코드, 턴 지연(ms)만 남는다.
