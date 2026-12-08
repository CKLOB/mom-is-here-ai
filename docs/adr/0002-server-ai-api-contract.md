# 0002. server ↔ AI API 계약

- 상태: 승인
- 날짜: 2026-12-08

## Context

엄빠 앱은 세 레포로 나뉜다. `mom-is-here-crossplatform`(앱), `mom-is-here-server`(Kotlin/Spring, 사용자·일정·작업·동의·가족 데이터 보유), 이 레포(AI 서비스). AI 기능은 대화, 클론 인터뷰, 브리핑, 잔소리, 가이드, 지식 검색, 냉장고 사진 분석, 음성, 실시간 통화까지 넓다 ([03](../plan/03-feature-list.md), [04](../plan/04-ai-eomppa.md), [05](../plan/05-life-care.md), [06](../plan/06-knowhow-connect.md), [08](../plan/08-screens.md)).

두 레포가 따로 개발되므로 호출 방향, 인증, 데이터 소유, 전송 방식, 스키마 원천, 에러, 버전 규약을 먼저 고정해야 한다. 개별 엔드포인트 스키마는 이 ADR의 범위가 아니다. 언어·프레임워크는 [#3](https://github.com/CKLOB/mom-is-here-ai/issues/3) ADR이 정한다. 이 ADR은 Python HTTP 서비스라는 것만 가정한다.

## Decision

### 1. 호출 방향: 앱 → server → AI

- 앱은 AI를 직접 호출하지 않는다. AI 서비스는 내부망에만 노출하고 server만 호출한다.
- AI는 server를 호출하지 않는다. 필요한 데이터는 server가 요청에 담아 보낸다.
- 예외는 실시간 통화(AI-06) 하나다. 음성 프레임을 Spring에서 중계하면 지연이 늘어나므로 앱이 AI의 WebSocket에 직접 연결한다. 이 연결은 server가 발급한 통화 티켓으로만 연다 (2절).
- 대안: 앱 → AI 전면 직접 호출. 인증·동의·과금 검사를 AI에도 중복 구현해야 해서 버렸다.

### 2. 인증

- server → AI: 환경별 서비스 토큰을 `Authorization: Bearer <token>`으로 보낸다. AI는 현재 키와 직전 키를 함께 받아 무중단 교체를 허용한다. 비밀은 두 레포 모두 시크릿 저장소에서 읽는다.
- 사용자 식별: server는 `X-User-Id`(내부 가명 ID)와 `X-Request-Id`를 보낸다. AI는 이 값을 로그·추적·격리 키로만 쓰고 사용자 인증은 하지 않는다.
- 통화 티켓(AI-06): server가 통화 시작 시 TTL 60초, 1회용 JWT를 서명해 앱에 준다. 클레임은 사용자 ID, 통화 세션 ID, 페르소나·음성 ID, 만료다. 서명 키는 서비스 토큰과 분리한다.

### 3. 데이터 소유: server가 원천, AI는 요청 단위 무상태

- 사용자 프로필, 안내 스타일, 승인된 부모 프로필, 대화 기록, 일정·날씨·작업 이력, 동의 상태는 server가 저장한다. server는 요청마다 필요한 맥락(최근 대화 N턴 포함)을 보낸다.
- AI는 사용자 데이터를 원본으로 저장하지 않는다. 냉장고 사진과 음성도 처리 후 버린다 ([08 §04](../plan/08-screens.md)).
- 예외는 검색 인덱스다. AI는 RAG용 벡터 인덱스를 소유한다.
  - 공통 지식(KNW-01): AI 레포가 출처·수집·갱신을 관리한다. 개인 데이터가 아니다.
  - 가족 지식·레시피(KNW-03), 승인된 부모 프로필 검색용 청크(AI-03): server가 원본을 보유하고 색인 API로 upsert·delete를 보낸다. 인덱스는 server 데이터에서 언제든 재구축할 수 있는 파생물이다.
  - 동의 철회·삭제 시 server는 delete를 반드시 호출한다. AI는 삭제를 동기적으로 반영한 뒤 2xx를 돌려준다.
- 음성 클로닝(AI-05)의 외부 제공자 음성 ID는 server가 저장하고 요청마다 넘긴다.
- 스케줄링(브리핑 시각, 잔소리 발송, 패턴 재추정 주기)은 server가 맡는다. AI에는 스케줄러를 두지 않는다.
- 대안: AI가 사용자 맥락 저장소를 따로 운영. 동의·삭제를 두 곳에서 맞춰야 하고 원천이 둘이 되어 버렸다.

### 4. 전송 방식

| 방식 | 대상 | 규약 |
|---|---|---|
| 동기 JSON | 기본값. 브리핑, 잔소리, 패턴 추정, 재료 인식, 레시피 추천, 장보기, 검색, 색인, STT/TTS | `application/json`. 이미지·음성은 `multipart/form-data`. server가 타임아웃을 정한다. |
| SSE | 사용자가 생성 과정을 보는 텍스트: 대화(AI-01·02·03), 가이드(KNW-02) | `text/event-stream`. 이벤트는 `delta`(텍스트 조각), `done`(최종 구조화 결과: 출처, 작업 후보, 부모 질문 전달 제안), `error`. server가 앱으로 중계하며 앱 쪽 전송 방식은 server가 고른다. |
| WebSocket | 실시간 통화(AI-06) | 앱 ↔ AI 직접. 오디오 프레임은 바이너리, 제어(음소거, 발화 중단, 종료, 작업 후보)는 JSON 텍스트 메시지. 통화 종료 시 AI가 요약·작업 후보를 server 콜백 없이 앱에 마지막 메시지로 보내고, 앱이 server에 등록한다. |

### 5. 스키마 원천: AI 코드에서 생성한 OpenAPI

- AI 서비스 코드의 요청·응답 모델에서 OpenAPI 3.1 문서를 생성하고, 이 레포에 `openapi.json`으로 커밋한다. 이 파일이 계약의 유일한 원천이다.
- server는 커밋된 버전을 고정해 Kotlin 클라이언트를 생성한다. 손으로 쓴 DTO 사본을 두지 않는다.
- SSE 이벤트와 WebSocket 메시지는 OpenAPI로 표현이 약하므로 같은 문서의 `components.schemas`에 메시지 스키마를 두고 설명에서 참조한다.

### 6. 에러 형식: RFC 9457 Problem Details

- 모든 4xx·5xx는 `application/problem+json`으로 응답한다. 필드는 `type`, `title`, `status`, `detail`에 확장 필드 `code`(안정적인 기계용 코드, 예: `INVALID_INPUT`, `CONTENT_BLOCKED`, `UPSTREAM_TIMEOUT`, `UPSTREAM_UNAVAILABLE`), `retryable`(bool), `requestId`를 더한다.
- 스트림 도중 실패는 SSE `error` 이벤트에 같은 본문을 담고 스트림을 닫는다. WebSocket은 같은 본문을 텍스트 메시지로 보낸 뒤 닫는다.
- server는 `code`와 `retryable`로만 분기한다. `detail` 문구에 의존하지 않는다.

### 7. 버전

- 경로에 주 버전을 둔다: `/v1/...`. 필드 추가처럼 하위 호환인 변경은 v1 안에서 한다. server 클라이언트는 모르는 필드를 무시해야 한다.
- 호환이 깨지는 변경은 `/v2`를 새로 열고, server가 옮길 때까지 v1을 함께 운영한다.
- `openapi.json`의 `info.version`은 SemVer로 올린다.

### 8. 초기 엔드포인트 그룹

| 그룹 | 기능 ID | 방식 | 비고 |
|---|---|---|---|
| `/v1/chat` | AI-01, AI-02, AI-03, CON-03 | SSE | 스타일·부모 프로필은 요청 파라미터. 가족 지식 부족 시 `done`에 부모 질문 전달 제안 |
| `/v1/clone` | AI-03 | 동기 | 인터뷰 다음 질문 생성, 인터뷰 기록 → 프로필 초안 |
| `/v1/patterns` | LIV-01 | 동기 | 이력 → 반복 패턴 추정. 관측과 추정을 구분해 반환 |
| `/v1/briefings` | LIV-02, LIV-05 | 동기 | 일정·날씨·미완료 작업 → 우선순위와 근거 |
| `/v1/nags` | LIV-03 | 동기 | 상황·스타일·강도 → 알림 문구 |
| `/v1/fridge` | LIV-07 | 동기 | 사진 → 재료 후보와 불확실도 |
| `/v1/recipes` | LIV-07, KNW-03 | 동기 | 확인된 재료 → 요리, 부족한 재료, 조리 단계 |
| `/v1/shopping-lists` | LIV-06 | 동기 | 레시피 + 보유 물품 → 부족 목록 |
| `/v1/knowledge` | KNW-01, KNW-03 | 동기 | 검색, 색인 upsert·delete |
| `/v1/guides` | KNW-02 | SSE | 준비물, 단계, 체크리스트 |
| `/v1/voice` | AI-04, AI-05 | 동기 | STT, TTS, 음성 클론 등록·삭제(P2) |
| `/v1/calls` | AI-06 | WebSocket | 통화 티켓으로 연결 |
| `/v1/health` | 공통 | 동기 | 인증 없음 |

LIV-04, CON-01, CON-02는 AI 엔드포인트가 없다. KNW-04의 검토 보조는 P2에서 필요할 때 추가한다.

## Consequences

- 쉬워지는 것: 인증·동의·데이터 삭제가 server 한 곳에 모인다. AI는 수평 확장과 재배포가 쉽다. server는 생성 클라이언트로 계약 변경을 컴파일 시점에 잡는다.
- 어려워지는 것: 요청마다 맥락을 보내므로 페이로드가 커지고, 맥락 선택 책임이 server에 생긴다. 실시간 통화만 AI를 외부에 노출하므로 그 경로에 별도 인증·속도 제한이 필요하다. 색인 동기화가 어긋나면 삭제된 가족 지식이 검색될 수 있으므로 재구축 절차가 필요하다.
- server 팀이 합의해야 할 것:
  1. AI를 내부망 전용으로 두고 server만 호출한다. 실시간 통화만 앱 직접 연결을 허용하고 server가 통화 티켓을 발급한다.
  2. 서비스 토큰 인증과 `X-User-Id`·`X-Request-Id` 전달.
  3. server가 맥락을 요청마다 보내고, 가족 지식·부모 프로필의 upsert·delete를 색인 API로 보낸다. 동의 철회 시 delete 호출은 필수다.
  4. SSE를 받아 앱에 중계한다.
  5. 이 레포의 `openapi.json`에서 클라이언트를 생성하고, Problem Details의 `code`·`retryable`로 분기한다.
  6. 브리핑·잔소리·패턴 재추정 스케줄링을 server가 맡는다.
- 후속 작업: server 레포에 이 ADR을 참조하는 합의 기록 남기기, `openapi.json` 생성과 CI 비교 검사 추가, 엔드포인트별 스키마 이슈 분리.
