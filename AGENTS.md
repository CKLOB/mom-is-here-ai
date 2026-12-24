# mom-is-here-ai

엄빠 앱의 AI 레포.

## Commands

- 로컬 실행: `cp .env.example .env && uv run uvicorn app.main:app --reload`
- 전체 검사 (CI와 동일): `./scripts/check.sh`. DB 테스트는 pgvector Postgres가 없으면 건너뛴다: `docker run -d -e POSTGRES_PASSWORD=postgres -p 5432:5432 pgvector/pgvector:pg17`
- 공통 지식 색인: `uv run python -m scripts.ingest_knowledge` (원본 형식·갱신 절차: `knowledge/README.md`). 색인 뒤 검색 평가: `uv run python -m evals.retrieval scripts.knowledge_search:chunk_ids`
- 답변 평가: `uv run python -m evals.answers <answers.jsonl>` — `evals/questions.jsonl` 기준으로 출처·필수 사실·금지 표현·AI 명시를 규칙 채점한다. 한 줄에 `{"id", "answer", "sources": [{"id", "category"}]}`.
- 답변 생성: `uv run python -m evals.chat_answers answers.jsonl` — 평가셋 질문을 대화 서비스(`/v1/chat`과 같은 경로)로 답해 위 형식으로 쓴다. 색인된 DB와 Anthropic·Voyage 키가 필요하다.
- 검색 평가: `uv run python -m evals.retrieval <module>:<function> [--k 5]` — 질문을 받아 결과 청크 id를 순위대로 돌려주는 함수의 hit@k·MRR을 `evals/questions.jsonl`의 정답 청크(`chunks`) 기준으로 잰다.
- 임베딩 모델 비교: `VOYAGE_API_KEY=<키> uv run python -m evals.compare_embeddings [--models ...] [--k 5]` — Voyage 후보 모델들의 hit@k·MRR·지연을 DB 없이 한 번에 비교해 마크다운 표로 출력한다 (ADR 0005).
- 임베딩 이전 비교: `uv run python -m evals.embedding_migration [--dry-run]` — 지금 모델(AI Hub)과 OpenGateway 모델의 hit@5·MRR·지연을 DB 없이 잰다 (ADR 0009). 키가 없으면 건너뛰고 55초에 멈춘다. AI Hub는 운영과 하루 한도를 나눠 쓴다.
- 가족 지식의 다음 모델 벡터 채우기: `uv run python -m scripts.backfill_family_embeddings` — 원문이 외부로 나간다. 먼저 `docs/setup/embedding-migration.md`를 읽는다.
- 통화 답변 길이·안전 안내 평가: `uv run python - < evals/call_turns.py` — 지어낸 통화 말을 실제 통화 경로로 답해 길이와 119·대피 안내 누락을 잰다. LLM 키가 필요하고 60초에 멈춘다. `--only avoided`는 못 먹는다고 기억한 음식을 권하는지 잰다.
- 통화의 앱 기록 답변 평가: `uv run python - < evals/call_records.py` — 지어낸 기록을 server가 찾은 것처럼 넣어, 틀린 금액·전체 개수 단정·남의 글의 지시 따르기·지어내기를 잰다. server는 부르지 않는다. LLM 키가 필요하고 60초에 멈춘다.
- 끼어들기 판단 평가: `uv run python -m evals.barge_in` — 지어낸 말로 `jev-omni`의 문턱값별 잘못 멈춤·놓침과 응답 시간을 잰다. `OPENGATEWAY_API_KEY`가 필요하고 60초에 멈춘다. 읽는 법은 `docs/bench/barge-in.md`.
- 채팅 답변 길이·외국어 평가: `uv run python - < evals/chat_length.py` — 지어낸 질문 10개를 실제 채팅 경로로 답해 글자 수·문장 수와 섞인 외국어 비율을 잰다. 지식 검색은 하지 않는다. LLM 키가 필요하고 질문마다 모델을 한 번 부르며 120초에 멈춘다. `--avoided --repeat 3`은 못 먹는다고 기억한 음식을 권하는지 잰다.
- 공유 팁 판정 평가: `uv run python - < evals/tip_moderation.py` — 지어낸 팁을 실제 판정 경로로 재서 위험·욕설·개인정보·지시 주입이 APPROVE된 수와 정상 팁이 막힌 비율을 보여 준다. LLM 키가 필요하고 60초에 멈춘다. `--only block|normal`로 나눠 잰다.
- 말로 앱 바꾸기 평가: `uv run python - --rules < evals/action_plan.py` — 지어낸 말로 시키지 않은 일을 만든 수와 규칙이 놓친 명령을 잰다. `--judge`는 규칙과 빠른 판단(jev-omni)을 문턱값별로 비교하며 `OPENGATEWAY_API_KEY`가 필요하다. 둘 다 빼면 실제 모델을 부르며 LLM 키가 필요하다. `--groups tip,recipe --only more`는 `ACTION_GROUPS`로 켜는 묶음을, `--device all --only more`는 폰이 실행하는 일을, `--only corrected`는 확인을 기다리는 중에 고쳐 말한 것을, `--only repeat`은 반복의 요일·시각·장소를 잰다. 60초에 멈춘다. 읽는 법은 `docs/bench/action-plan.md`.
- 웹에서 찾아 답하기 평가: `uv run python - --rules < evals/web_search.py` — 지어낸 말로 규칙이 놓친 말과 잘못 찾는 말을 키 없이 잰다. `--judge`는 빠른 판단의 문턱값을, 둘 다 빼면 실제 검색과 답을 잰다(유료). `OPENGATEWAY_API_KEY`가 필요하고 60초에 멈춘다. 읽는 법과 켜는 절차는 `docs/bench/web-search.md`.
- 구조화 출력·짧은 문구 모델 비교: `uv run python -m evals.task_models [--dry-run] [--baseline]` — 브리핑·잔소리·요리·클론·팁 등을 지어낸 입력으로 앱과 같은 경로에 넣어 성공률·시간·비용을 잰다. `OPENGATEWAY_API_KEY`가 필요하다. 읽는 법은 `docs/bench/task-models.md`.
- 냉장고 사진 모델 비교: `uv run python -m evals.fridge_models [--dry-run] [--baseline]` — 공개 사진 8장을 앱과 같은 경로로 보내 재료 누락·지어낸 재료·시간·비용을 잰다. `OPENGATEWAY_API_KEY`가 필요하다. 읽는 법과 켜는 절차는 `docs/bench/fridge-models.md`.
- 음성 평가(STT CER · 통화 지연 · TTS 샘플): `evals.stt_cer`, `evals.call_latency`, `evals.tts_samples` — 측정 절차와 실행 예시는 `docs/bench/voice-listening-and-latency.md` 참고. 키가 없으면 건너뛴다.

## Conventions

- API JSON 필드는 camelCase다. 요청·응답 모델은 `app/schemas.py`의 `CamelModel`을 상속한다.

## Docs

- `docs/plan/` — 제품 기획서. 기능·범위를 판단하기 전에 `docs/plan/README.md` 목차를 보고 필요한 파일만 읽는다 (기능 목록·V1 범위는 `03`, 화면 구성은 `08`). 기준 문서는 docx이고 md는 변환본이다. 에이전트는 기획서를 수정하지 않는다.
- `docs/adr/` — Architecture Decision Record. 되돌리기 어려운 기술 결정(스택, 아키텍처, 외부 서비스, 데이터 모델, 레포 간 API 계약)을 내릴 때 `0000-template.md`를 복사해 다음 번호로 `NNNN-kebab-title.md`를 만든다. 승인된 ADR은 고치지 않는다. 결정이 바뀌면 새 ADR을 만들고 이전 ADR 상태를 `Superseded by`로 바꾼다.
- `docs/api/` — `openapi.json`이 담지 못하는 계약 (WebSocket 메시지 규약 등). 코드와 같은 PR에서 고친다.
- `docs/policy/` — 서비스 안전·개인정보·외부 사칭 방지 정책 문서.
- `docs/setup/` — 운영 설정·전환 절차 문서.
- `docs/bench/` — 음성 청취·지연 등 실측 벤치마크 절차 문서.
- 다른 종류의 문서가 필요하면 `docs/<kind>/`를 만들고 이 목록에 한 줄 추가한다.
