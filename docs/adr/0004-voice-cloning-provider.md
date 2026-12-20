# 0004. 음성 클로닝 제공자: ElevenLabs 즉시 음성 클로닝(IVC)

- 상태: 승인
- 날짜: 2026-12-14

## Context

[ADR 0003 §4](0003-voice-provider-and-realtime-call.md)는 AI-05 음성 클로닝(P2) 제공자 결정을 새 ADR로 미뤘고, 그때 확인할 최소 요건 5개를 남겼다. 이 ADR이 그 결정이다 ([#56](https://github.com/CKLOB/mom-is-here-ai/issues/56), [#20](https://github.com/CKLOB/mom-is-here-ai/issues/20)).

server는 이미 ElevenLabs IVC를 직접 부르고 있다 (server ADR 0010, 0012. `ElevenLabsVoiceCloneClient`):

- 등록: `POST /v1/voices/add` (multipart `name`, `files`). 응답의 `voice_id`만 저장한다.
- 삭제: `DELETE /v1/voices/{voice_id}`. 404는 이미 지운 것으로 본다.
- 합성: `POST /v1/text-to-speech/{voice_id}`.

server ADR 0015는 제공자 호출을 이 레포로 모으기로 했다. 따라서 음색 등록·삭제도 이 레포가 ElevenLabs를 부른다. 합성은 이미 `/v1/voice/speech`의 `voiceId`로 된다. 음성 STT·TTS 제공자가 이미 ElevenLabs이므로 키와 계정도 하나다.

## Decision

ElevenLabs IVC를 채택한다. 본인 확인·성인 확인·별도 동의·합성 횟수 제한은 server가 한다 ([ADR 0002 §3](0002-server-ai-api-contract.md), server ADR 0012). 이 레포는 검사하지 않는다.

### ADR 0003 §4 최소 요건 검토

| # | 요건 | 판단 | 근거와 조건 |
|---|---|---|---|
| 1 | 본인 확인·성인 여부·별도 음성 동의는 server가 기록한다 | 충족 | IVC의 제공자 동의 체크는 쓰지 않는다. server가 `VOICE_CLONE` 동의, 비밀번호 재확인, 만 19세 이상 확인을 기록한다 (server ADR 0010). |
| 2 | API로 음성과 원본 샘플을 함께 삭제하고, 삭제 완료를 확인할 수 있다 | 일부 충족 | `DELETE /v1/voices/{voice_id}`가 있다. 이 레포는 제공자 응답이 2xx이거나 404일 때만 2xx를 돌려주고, 삭제 뒤 합성은 404 `VOICE_NOT_FOUND`로 막는다. 공식 문서에서 원본 샘플까지 함께 지워지는지는 확인하지 못했다. 실제 키로 확인한다 (후속). |
| 3 | 음성 데이터 학습 제외를 계약이나 설정으로 보장한다 | 조건부 충족 | 계정 설정 "Data use" opt-out으로 한다. 클로닝은 ZRM 대상이 아니다 (ADR 0003 조사). 사용자 샘플을 보내기 전에 opt-out을 켜는 것을 운영 체크리스트에 둔다. |
| 4 | 생성 음성 추적(워터마크·생성 이력) 수단이 있다 | 일부 충족 | 제공자가 생성 오디오에 워터마크를 넣고 확인 API를 둔다고 문서에 있다 (server ADR 0012). 우리 모델·요금제에서 실제로 들어가는지는 확인하지 못했다. 생성 이력은 server의 합성 감사 로그(`voice_clone_synthesis`)가 맡는다. |
| 5 | 제공자 음성 ID는 server가 저장한다 | 충족 | 이 레포는 `voiceId`를 저장하지 않는다. 등록 응답으로 돌려주고, 합성 요청마다 server가 넘긴다. |

2·4번은 제공자 기능 존재까지만 확인했고 동작은 확인하지 못했다. P2 출시 전에 실제 키로 등록 → 합성 → 삭제 → 합성 실패를 확인하는 것을 출시 조건으로 둔다. 확인에서 실패하면 새 ADR로 제공자를 다시 정한다.

### API 계약

- `POST /v1/voice/clones` — multipart `audio` 파일 하나(`audio/*`, 10MB 이하). 201 `{"voiceId"}`. 샘플은 제공자로 보내기만 하고 저장하지 않는다 (ADR 0002 §3). 제공자 쪽 음색 이름은 `mom-is-here-<무작위>`이며 개인정보를 넣지 않는다. 쓸 수 없는 샘플(제공자 400·422)은 422 `INVALID_INPUT`이다.
- `DELETE /v1/voice/clones/{voiceId}` — 제공자에서 삭제된 뒤 204. 제공자 404는 이미 지운 것으로 보고 204다. 제공자 장애는 503·504 (`retryable: true`)라서 server가 재시도할 수 있다.
- `POST /v1/voice/speech`에 없는 음색 `voiceId`를 보내면 404 `VOICE_NOT_FOUND`다. server는 이 코드로 기본 음성 전환을 정한다.

### 버린 대안

- Typecast: 동의 증빙 책임이 호출자에게 있고 기본 학습 사용이다. server가 이미 ElevenLabs로 구현했으므로 바꿀 이유가 없다.
- ElevenLabs PVC: 본인 목소리 검증 녹음이 필수라 부모 음성을 자녀가 등록하는 흐름에 맞지 않는다.
- OpenAI 맞춤 음성, Gemini Voice replication: 영업 승인 또는 Tier 3가 필요해 지금 쓸 수 없다 (ADR 0003, server ADR 0010).

## Consequences

- 쉬워지는 것: 제공자 키와 호출이 이 레포 한 곳에 모인다. server는 서비스 토큰으로 등록·삭제·합성을 모두 부른다. 제공자를 바꿔도 server 계약은 그대로다.
- 어려워지는 것: 음성 데이터가 미국 제공자로 나간다. 학습 opt-out은 계정 설정이라 설정이 풀리면 보장이 깨진다. 샘플 삭제 보장은 제공자 문서에 기대고 있다.
- 사칭 방지: 기술 검사는 server가 한다 (동의, 소유자·연결 확인, 읽을 문장을 AI 답변으로 제한, 횟수 제한). 이 레포는 합성 요청의 금지 표현 가드(`CONTENT_BLOCKED`)만 한다. 정책 문서화는 #20이 남는다.
- 후속 작업: 실제 키로 등록·합성·삭제·워터마크 확인, 운영 체크리스트에 학습 opt-out 추가, server의 `ElevenLabsVoiceCloneClient`를 이 API 호출로 바꾸기 (server 팀).
