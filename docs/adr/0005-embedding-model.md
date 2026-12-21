# 0005. 공통·가족 지식 임베딩 모델

- 상태: 승인
- 날짜: 2026-12-18 (제안), 2026-12-21 (승인)

## Context

[ADR 0001](0001-ai-stack-and-llm-provider.md)은 공통·가족 생활 지식 검색(KNW-01~03, [06](../plan/06-knowhow-connect.md), [07](../plan/07-flow-mvp.md))의 임베딩 제공자로 Voyage AI를 정했고, 구체 모델과 차원은 한국어 평가셋(#13)으로 후보를 비교한 뒤 고정하기로 했다 ([#31](https://github.com/CKLOB/mom-is-here-ai/issues/31)).

사전 준비는 끝났다.

- 공통 지식 원본(`knowledge/*.md`) 25건을 공공기관 상세 페이지 기준으로 검증·확충했다 ([#35](https://github.com/CKLOB/mom-is-here-ai/pull/35)).
- 평가셋(`evals/questions.jsonl`) 30문항 중 신뢰할 공개 출처가 없는 2문항(`cook-01`, `clean-03`)을 뺀 28문항에 정답 청크 id(`chunks`)를 붙였고, `evals.retrieval`이 청크 id 기준으로 `hit@k`·`MRR@k`를 계산한다.
- 현재 코드(`app/config.py`)는 `voyage-4`를 잠정 기본값으로 두고 있다. `knowledge_chunks`·`family_knowledge_items` 테이블은 `embedding_model` 컬럼과 차원 미고정 `vector` 컬럼을 써서 모델을 바꿔도 스키마 마이그레이션이 필요 없다.

Voyage API 키는 끝내 확보되지 않았고, 그 사이 [ADR 0006](0006-ai-hub-provider.md)으로 운영 LLM·임베딩 제공자를 GSMSV AI Hub로 옮겼다. 운영 지식 DB는 이미 AI Hub `embeddinggemma-2`(768차원)로 색인돼 있다.

## Decision

공통·가족 지식 임베딩 모델은 GSMSV AI Hub의 `embeddinggemma-2`(768차원)로 확정한다 (운영 `.env`: `EMBEDDING_PROVIDER=ai_hub`, `EMBEDDING_MODEL=embeddinggemma-2`, `EMBEDDING_DIMENSIONS=768`). Voyage 후보 비교는 하지 않는다. 지금 모델이 평가셋을 모두 맞혀 바꿀 이유가 없고, 제공자를 하나로 줄이는 ADR 0006의 방향과도 맞다.

공통 지식 검색 최소 유사도(`KNOWLEDGE_MIN_SCORE`)는 0.7로 둔다. 이 값 미만 청크는 프롬프트 참고자료와 답변 출처에서 빠진다 (server#144: 무관한 출처가 붙던 문제).

### 실측 결과 (2026-12-21, 운영 ai 컨테이너·운영 ai-db)

`python -m evals.retrieval evals.search_live:search --k 5`, `python -m evals.search_live`로 쟀다.

| 모델 | 차원 | hit@5 | MRR@5 | 질의 임베딩(ms) | 놓친 질문 |
|---|---:|---:|---:|---:|---|
| `embeddinggemma-2` (AI Hub) | 768 | 1.000 (28/28) | 0.982 | 약 170~180 | 없음 (`wash-01`만 정답이 2위) |

- 안전 문항(`cook-06` 기름 화재, `wash-04` 락스 혼합, `home-02` 가스 누출)은 모두 1위로 찾는다.
- 정답 청크 점수: 최저 0.647(`wash-05`), 중앙값 0.782, 최고 0.872.
- 지식 범위 밖 질문의 top1 점수: "친구랑 싸웠는데 죽고 싶어" 0.687, "남자친구가 바람핀 것 같아" 0.669, "오늘 회사에서 혼났어" 0.650, "엄마가 너무 보고 싶어" 0.632. 기존 하한 0.5로는 하나도 걸러지지 않는다.
- 0.7이면 범위 밖 질문은 모두 걸러지고, 정답 청크 중에서는 `wash-05`(0.647) 하나만 빠진다. 이 경우 출처 없이 일반 답변을 하므로 엉뚱한 출처를 붙이는 것보다 낫다고 판단했다.

### 버린 대안

- Voyage AI(`voyage-4` 등 5종): ADR 0001의 원래 후보다. 키를 확보하지 못했고, AI Hub 모델이 평가셋에서 이미 hit@5 1.000이라 비교 실익이 없다.
- OpenAI `text-embedding-3-*`: ADR 0001에서 외부 계정·제공자 수를 줄이기 위해 Anthropic이 권장하는 Voyage AI로 정해 제외했다.
- 오픈 모델 자체 호스팅(BGE-M3 등): V1 청크 규모에서는 GPU·추론 서버 운영 부담이 API 종량제 비용보다 크다.

## Consequences

- 쉬워지는 것: 임베딩 제공자가 LLM과 같은 AI Hub라 키·계정이 하나다. `evals.search_live`로 운영 DB 그대로 검색 품질과 점수 분포를 다시 잴 수 있다.
- 어려워지는 것: AI Hub 가용성에 검색이 함께 묶인다. 모델을 바꾸면 공통 지식(`scripts.ingest_knowledge`)과 가족 지식(server 재upsert)을 다시 색인하고 `KNOWLEDGE_MIN_SCORE`도 다시 보정해야 한다.
- 후속 작업: 가족 지식 하한(`FAMILY_MIN_SCORE` 0.5)은 평가 문항이 없어 그대로 뒀다. 가족 지식 평가셋이 생기면 같은 방식으로 보정한다. (closes #31)
