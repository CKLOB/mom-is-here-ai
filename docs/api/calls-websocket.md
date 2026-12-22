# `/v1/calls` 실시간 통화 WebSocket 규약 (AI-06)

`openapi.json`은 WebSocket 경로를 담지 않는다. 메시지 모양의 원천은 `openapi.json`의 `components.schemas`이고(이 문서의 `CallTicket` 같은 이름), 이 문서는 연결 흐름과 규칙을 적는다. 결정 배경은 [ADR 0002](../adr/0002-server-ai-api-contract.md) §1·§2·§4·§6, [ADR 0003](../adr/0003-voice-provider-and-realtime-call.md) §2에 있다.

## 연결

- 주소: `wss://<AI 서비스>/v1/calls`
- 헤더: `Authorization: Bearer <통화 티켓>`

## 통화 티켓 (server가 발급)

HS256 JWT. 서명 키는 AI 서비스의 `CALL_TICKET_SECRET`과 같은 값이고, 서비스 토큰과 다른 값이다. 헤더 `alg`는 `HS256`만 받는다. 클레임은 `CallTicket` 스키마다. `exp`는 발급 후 60초, `jti`는 만료 전까지 한 번만 받는다.

`persona`(`mom` | `dad`, 선택)는 통화 페르소나다. AI는 그 페르소나의 기본 음성(`CALL_MOM_VOICE_ID`·`CALL_DAD_VOICE_ID`, 비어 있으면 `TTS_VOICE_ID`)으로 말하고 시스템 프롬프트에 엄마·아빠 말투 지시를 더한다. 기본 음성은 복제 음색이 아니므로 "합성 음성" 안내를 하지 않는다. `voiceId`는 동의받은 복제 음색 전용이다. 있으면 `persona` 기본 음성보다 우선하고 "합성 음성" 안내를 한다. `persona`가 없으면 기본 합성 음성을 쓴다 (하위 호환). `CallContext.customPersona`가 있으면 말투·캐릭터 설정은 `customPersona`가 티켓 `persona`와 `parentProfile`보다 우선한다.

`language`(`ko` | `en` | `ja`, 선택, 기본 `ko`)는 통화 언어다. STT·TTS의 `language_code`, 시작 안내·마무리·대체 고정 문구, 답변과 요약의 언어를 정한다. 시작 안내는 모든 언어에서 AI 통화임을 밝힌다. 다른 값이면 티켓을 거부한다.

`ctxHash` 계산: server가 통화 맥락 JSON을 문자열로 직렬화하고, 그 UTF-8 바이트의 SHA-256을 구한다. 앱은 **그 문자열을 바꾸지 않고** 첫 텍스트 메시지로 보낸다. 다시 파싱·직렬화하면 공백·키 순서·이스케이프가 바뀌어 해시가 달라진다. AI는 받은 바이트 그대로 해시한다 (정규화 없음).

## 순서

1. 앱 → AI: `CallContext` (텍스트, 연결 후 10초 안). `/v1/chat` 요청에서 `message`를 뺀 모양이다.
2. AI → 앱: 시작 안내 음성 (고정 문구, AI 통화임을 밝힌다. 복제 음색 `voiceId`가 있으면 합성 음성임도 밝힌다. `persona`만 있으면 밝히지 않는다). 끼어들기로 끊기지 않는다.
3. AI → 앱: `Listening`
4. 앱 → AI: 마이크 오디오 프레임을 계속 보낸다. AI는 발화가 끝나면 답변 음성을 문장 단위로 보낸다. AI가 말하는 중(보낸 음성의 재생이 끝날 것으로 보는 시각까지)에 확정된 발화는 답변을 끊지 않는다. 모아 뒀다가 재생이 끝나면 이어서 답한다. AI가 말하는 중이거나 재생이 끝난 뒤 3초 안에 확정된 발화가 AI가 방금 한 말(시작 안내 포함)의 전부나 일부와 거의 같으면 에코로 보고 버린다. 짧은 말과 새 내용이 붙은 말은 버리지 않는다.
5. 앱 → AI: `CallControl` `end` → AI → 앱: `CallSummaryMessage` → AI가 코드 1000으로 닫는다.
6. 최대 통화 시간(`CALL_MAX_SECONDS`, 기본 30분)에 닿으면 AI가 고정 마무리 문장 음성을 보낸 뒤 5와 같이 요약을 보내고 닫는다.

## 오디오 (바이너리 프레임)

양방향 모두 PCM 16비트 리틀엔디언, 16kHz, 모노. 앱 → AI 프레임은 16000바이트(0.5초) 이하여야 한다. 넘는 프레임은 버린다. 20~100ms 프레임을 권장한다. 앱은 반향 제거(OS 음성 통화 모드)를 켠다.

## 앱 → AI 제어 (텍스트, `CallControl`)

| `type` | 뜻 |
|---|---|
| `mute` / `unmute` | 음소거. 음소거 중 프레임은 무음으로 바꿔 STT에 보낸다 |
| `interrupt` | AI 발화 중단 (발화 중단 버튼) |
| `end` | 통화 종료. 요약을 받고 닫힌다 |

모르는 제어 메시지는 무시한다.

## AI → 앱 메시지 (텍스트)

| 스키마 | 언제 |
|---|---|
| `Listening` | 시작 안내를 다 보냈다 |
| `Interrupt` | AI 발화를 멈췄다. 앱은 재생 버퍼를 비운다. AI가 말하는 중에 앱이 `interrupt`를 보내면 온다. 모아 둔 발화도 버린다 |
| `Latency` | 턴마다 한 번. 발화 확정 전사 수신 → 첫 답변 음성 프레임 전송까지. AI가 말하는 중에 확정된 발화는 앞 답변의 재생이 끝난 때부터 잰다 (재생을 기다린 시간은 넣지 않는다). 답변 대신 읽은 고정 문장도 답변 음성으로 본다 |
| `CallSummaryMessage` | `end`나 최대 통화 시간 뒤 마지막 메시지. 작업 후보는 앱이 사용자 확인 뒤 server에 등록한다. 요약 실패나 사용자 발화 없음이면 빈 값 |
| `CallError` | 이 뒤 연결이 닫힌다. 닫기 코드는 `4000 + problem.status` |

## 오류

| 상황 | `problem.code` | 닫기 코드 |
|---|---|---|
| 티켓 없음·형식·서명·만료·재사용, AI에 서명 키 미설정 | `UNAUTHORIZED` | 4401 |
| 맥락 해시가 `ctxHash`와 다름 | `CONTEXT_MISMATCH` | 4422 |
| 맥락 JSON 형식 오류, 10초 안에 맥락이 오지 않음 | `INVALID_INPUT` | 4422 |
| 삭제·철회되었거나 없는 복제 음색(`voiceId`) | `VOICE_NOT_FOUND` | 4404 |
| STT·TTS 제공자 장애, STT 연결 종료, 답변 생성의 재시도 가능한 오류 연속 3번 | `UPSTREAM_UNAVAILABLE` / `UPSTREAM_TIMEOUT` (`retryable: true`) | 4503 / 4504 |
| 답변 생성의 재시도할 수 없는 제공자 오류 | `UPSTREAM_QUOTA_EXHAUSTED` / `UPSTREAM_INVALID_RESPONSE` (`retryable: false`) | 4503 / 4502 |
| 그 밖의 내부 오류 | `INTERNAL_ERROR` | 4500 |

아래 실패는 통화를 끊지 않고 `CallError`도 보내지 않는다.

- 지식 검색 실패(`ProblemError`): 근거 없이 답한다.
- 답변 생성이 재시도 가능한 오류로 실패: 통화 언어의 고정 문장으로 다시 말해 달라고 한다. 이미 읽은 문장은 기록에 남는다. 답변 생성이 성공하면 연속 실패 횟수를 0으로 되돌린다.

연결이 끊기면(`end` 없이) 요약을 보내지 않는다.

## 녹음·보관

오디오와 전사문은 저장하지 않고 로그에 남기지 않는다. 대화 기록은 연결 동안 메모리에만 있다. 로그에는 `sid`, 오류 코드, 턴 지연(ms)만 남는다.
