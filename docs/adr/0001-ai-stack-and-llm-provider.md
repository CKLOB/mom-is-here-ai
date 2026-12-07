# 0001. AI 서비스 스택과 LLM 제공자

- 상태: 제안
- 날짜: 2026-12-08

## Context

이 레포는 엄빠 앱의 AI 서비스다. 앱(`mom-is-here-crossplatform`)은 서버(`mom-is-here-server`)를 거쳐 이 서비스를 호출한다. 서버 ↔ AI API 계약은 별도 ADR(#4)에서 정한다.

기획서가 AI에 요구하는 일은 다음과 같다.

- 생활 질문 대화와 안내 스타일 적용 (AI-01·02, [04](../plan/04-ai-eomppa.md))
- 공통·가족 생활 지식 검색과 출처 구분 (KNW-01~03, RAG)
- 부모 클론 인터뷰·프로필 생성 (AI-03)
- 브리핑·잔소리 문구 생성 (LIV-02·03, [05](../plan/05-life-care.md))
- 냉장고 사진 식재료 인식 (LIV-07, [08](../plan/08-screens.md))
- 음성 대화 STT/TTS, 실시간 AI 통화, 음성 클로닝 (AI-04·05·06)

P0는 텍스트 대화·RAG·클론이고, 음성과 비전은 P1, 음성 클로닝은 P2다 ([07](../plan/07-flow-mvp.md)). 모든 답변은 한국어이며, "AI임을 명시하고 부모가 하지 않은 말을 부모 발언으로 만들지 않는다"는 원칙을 지켜야 한다.

레포 하네스에는 이미 `fastapi-arch`, `python-patterns`, `python-testing`, `docker` 스킬이 들어 있다.

## Decision

| 항목 | 선택 | 검토한 대안 |
|---|---|---|
| 언어·런타임 | Python 3.13 | TypeScript(Node), Kotlin |
| 웹 프레임워크 | FastAPI (+ Pydantic v2, uvicorn) | Litestar, Flask, Django |
| 패키지 매니저 | uv (`pyproject.toml` + `uv.lock`) | Poetry, pip + requirements |
| 테스트·린트·타입 | pytest, ruff (lint + format), mypy | unittest, black + flake8, pyright |
| 대화 LLM | Anthropic Claude Sonnet 5.5 (`claude-sonnet-5-5`) | OpenAI GPT 계열, Google Gemini |
| 경량 작업 LLM | Claude Haiku 5.5 (`claude-haiku-5-5`) | 대화 모델 단일 사용 |
| 비전(식재료 인식) | Claude Sonnet 5.5 이미지 입력 | 전용 비전 API, Gemini |
| 임베딩 | Voyage AI 다국어 임베딩 (모델은 KNW-01에서 평가 후 고정) | OpenAI `text-embedding-3`, 오픈 모델 자체 호스팅 |
| 벡터 저장소 | PostgreSQL + pgvector | Pinecone, Qdrant, Chroma |
| STT/TTS/실시간 음성 | **보류** — P1 착수 전 별도 ADR | — |

### 언어·프레임워크: Python + FastAPI

- LLM·임베딩·평가 생태계(SDK, 토크나이저, 평가 도구)가 Python에 가장 먼저 나온다.
- FastAPI는 async 스트리밍(SSE·WebSocket)과 Pydantic 스키마로 서버와의 계약을 OpenAPI로 자동 노출한다. #4 계약 작업에 그대로 쓸 수 있다.
- 하네스 스킬이 이미 이 조합을 전제로 한다. 하네스를 바꿀 이유가 없다.
- TypeScript는 서버/앱과 언어를 맞출 수 있지만, 이 레포는 독립 서비스이고 AI 라이브러리 선택지가 좁다. Litestar는 대안으로 충분하지만 팀 친숙도와 자료 양에서 FastAPI가 앞선다.

### 패키지·품질 도구: uv, pytest, ruff, mypy

- uv는 설치·잠금·Python 버전 관리를 한 도구로 하고 Docker 빌드가 빠르다.
- ruff 하나로 lint와 format을 끝낸다. mypy는 Pydantic 플러그인 지원이 안정적이다.

### LLM: Claude Sonnet 5.5 + Haiku 5.5

- 한 제공자로 대화·스타일·클론 인터뷰·비전을 모두 처리한다. 키·과금·장애 대응이 하나로 줄어든다.
- 대화·클론·비전은 Sonnet 5.5(입력 $2 / 출력 $10 per 1M 토큰)를 쓴다. 문구 생성·분류·요약 같은 대량 작업은 Haiku 5.5($0.10 / $0.50)로 내린다.
- 긴 시스템 프롬프트(스타일·부모 프로필)는 prompt caching으로 비용을 줄인다.
- 구조화 출력(`output_config.format`)으로 식재료 목록·작업 후보를 스키마로 받는다.
- 모델 호출은 한 모듈 뒤에 둔다. 제공자를 바꿀 때 그 모듈만 고친다. 범용 다중 제공자 추상화(LangChain 등)는 쓰지 않는다.
- GPT·Gemini도 성능은 충분하다. Gemini는 음성(Live API)·임베딩까지 한 제공자로 묶을 수 있다는 장점이 있다. 음성 ADR에서 이 점을 다시 검토한다.

### 임베딩: Voyage AI

- Anthropic은 임베딩 모델을 제공하지 않는다. Anthropic이 권장하는 Voyage AI를 쓴다.
- 구체 모델과 차원은 KNW-01에서 한국어 평가셋(#13)으로 후보를 비교한 뒤 고정한다. 모델을 바꾸면 전체 재색인이 필요하므로 컬럼에 모델 이름을 같이 저장한다.

### 벡터 저장소: PostgreSQL + pgvector

- V1 지식 베이스는 수천~수만 건 규모다. 전용 벡터 DB가 필요 없다.
- 가족 지식은 사용자·가족 단위 권한 필터가 필수다. 일반 SQL `WHERE`와 같은 트랜잭션으로 처리할 수 있다.
- 관리형 Postgres는 어느 클라우드에나 있다. 운영 대상이 하나 늘지 않는다.
- 서버 레포가 Postgres를 쓰면 같은 인스턴스의 별도 스키마/DB를, 아니면 AI 전용 Postgres를 둔다. 데이터 소유 경계는 #4에서 정한다.

### 음성: 별도 ADR로 보류

- STT/TTS(AI-04)와 실시간 통화(AI-06)는 P1이고, 음성 클로닝(AI-05)은 P2다.
- 실시간 통화는 지연·발화 중단이 핵심이라 제공자 선택이 아키텍처(WebRTC/WebSocket 중계 위치)를 좌우한다. 한국어 음성 품질을 실제로 들어 보고 정한다.
- 후보: OpenAI Realtime, Gemini Live, STT/LLM/TTS 파이프라인(예: 국내 STT + Claude + ElevenLabs·Typecast 등). 음성 클로닝 동의·삭제 요건도 그 ADR에서 다룬다.

## Consequences

- 쉬워지는 것: 하네스 스킬을 그대로 쓴다. P0 범위(대화·RAG·클론)를 외부 계정 두 개(Anthropic, Voyage)와 Postgres 하나로 시작한다.
- 어려워지는 것: 서버와 언어가 다를 수 있어 공유 타입은 OpenAPI 스키마로만 맞춘다. LLM 제공자 장애 시 대체 경로가 없다. 장애 대응 수준은 운영 단계에서 다시 본다.
- 개인정보: 대화·부모 인터뷰·냉장고 사진이 외부 API로 나간다. 제공자 데이터 보관 정책과 동의 문구 반영을 구현 전에 확인한다.
- 후속 작업:
  - #4 서버 ↔ AI API 계약 ADR
  - 프로젝트 스캐폴딩(`pyproject.toml`, FastAPI 앱, Dockerfile, CI)
  - KNW-01에서 임베딩 모델 평가·고정 (#11, #13)
  - P1 착수 전 음성 제공자 ADR (#14, #15)
