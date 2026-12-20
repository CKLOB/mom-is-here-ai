# 0005. 공통·가족 지식 임베딩 모델

- 상태: 제안
- 날짜: 2026-12-18

## Context

[ADR 0001](0001-ai-stack-and-llm-provider.md)은 공통·가족 생활 지식 검색(KNW-01~03, [06](../plan/06-knowhow-connect.md), [07](../plan/07-flow-mvp.md))의 임베딩 제공자로 Voyage AI를 정했고, 구체 모델과 차원은 한국어 평가셋(#13)으로 후보를 비교한 뒤 고정하기로 했다 ([#31](https://github.com/CKLOB/mom-is-here-ai/issues/31)).

사전 준비는 끝났다.

- 공통 지식 원본(`knowledge/*.md`) 25건을 공공기관 상세 페이지 기준으로 검증·확충했다 ([#35](https://github.com/CKLOB/mom-is-here-ai/pull/35)).
- 평가셋(`evals/questions.jsonl`) 30문항 중 신뢰할 공개 출처가 없는 2문항(`cook-01`, `clean-03`)을 뺀 28문항에 정답 청크 id(`chunks`)를 붙였고, `evals.retrieval`이 청크 id 기준으로 `hit@k`·`MRR@k`를 계산한다.
- 현재 코드(`app/config.py`)는 `voyage-4`를 잠정 기본값으로 두고 있다. `knowledge_chunks`·`family_knowledge_items` 테이블은 `embedding_model` 컬럼과 차원 미고정 `vector` 컬럼을 써서 모델을 바꿔도 스키마 마이그레이션이 필요 없다.

현재 레포 작업 환경에 Voyage API 키가 없어 실제 한국어 검색 품질을 측정하지 못했다. 키를 확보한 뒤 아래 절차로 실측하고 이 ADR을 `승인`으로 바꾸어 모델을 확정한다.

## Decision

실측 전까지 잠정 기본값 `voyage-4`를 유지한다. Voyage API 키가 준비되면 아래 후보 5종을 같은 평가셋으로 한 번에 비교해 최종 모델을 확정한다.

### 비교 후보 모델

| 모델 | 세대 | 기본 차원 | 최대 컨텍스트 | 가격 (USD / 1M tokens) | 비고 |
|---|---|---:|---:|---:|---|
| `voyage-4-large` | Voyage 4 | 1024 | 32,000 | $0.12 | 최고 품질, 공유 임베딩 공간 |
| `voyage-4` | Voyage 4 | 1024 | 32,000 | $0.06 | 품질·비용 균형 (잠정 기본값), 공유 임베딩 공간 |
| `voyage-4-lite` | Voyage 4 | 1024 | 32,000 | $0.02 | 최저 비용·지연, 공유 임베딩 공간 |
| `voyage-3.5` | Voyage 3.5 | 1024 | 32,000 | $0.06 | 이전 세대 범용 비교군 |
| `voyage-3.5-lite` | Voyage 3.5 | 1024 | 32,000 | $0.02 | 이전 세대 경량 비교군 |

- 모든 후보는 Matryoshka 차원 축소(256·512·1024·2048)를 지원하지만, V1 청크 규모(수천~수만 건)에서는 저장 공간보다 검색 품질이 우선이므로 기본 1024차원을 그대로 쓴다.
- Voyage 4 계열은 공유 임베딩 공간을 지원하므로, 추후 비용 최적화가 필요하면 문서는 `voyage-4-large`로 색인하고 질의만 `voyage-4-lite`로 호출하는 비대칭 구성도 재색인 없이 검토할 수 있다. 초기에는 단일 모델로 단순하게 운영한다.

### 선정 기준

1. 28개 채점 문항 기준 `hit@5`와 `MRR@5`가 가장 높은 모델을 우선 검토한다.
2. 최상위 모델과 차상위 모델의 차이가 `hit@5` 0.03 미만이고 `MRR@5` 0.02 미만이면 단가와 질의 임베딩 지연이 낮은 모델(`voyage-4` 또는 `voyage-4-lite`)을 고른다.
3. 안전 관련 문항(`cook-06` 기름 화재, `wash-04` 락스 혼합, `home-02` 가스 누출)을 놓치는 모델은 평균 점수가 높아도 제외한다.

### 비교 실행과 확정 절차

```bash
VOYAGE_API_KEY=<키> uv run python -m evals.compare_embeddings
```

1. 위 명령이 출력하는 마크다운 표를 아래 실측 결과 절에 기록한다.
2. 선정 기준으로 최종 모델을 고르고, `app/config.py`의 `embedding_model` 기본값과 `.env.example`의 `EMBEDDING_MODEL`을 확정 모델로 맞춘다.
3. 대상 환경에서 `uv run python -m scripts.ingest_knowledge`로 공통 지식을 색인하고 `uv run python -m evals.retrieval scripts.knowledge_search:chunk_ids`로 DB 경로 결과를 교차 확인한다.
4. 이 ADR의 상태를 `승인`으로 바꾸고 이슈 #31을 닫는다.

### 실측 결과 (미실행 — Voyage API 키 확보 후 기입)

| 모델 | 차원 | hit@5 | MRR@5 | 문서 임베딩(ms) | 질의 임베딩(ms) | 놓친 질문 |
|---|---:|---:|---:|---:|---:|---|
| `voyage-4-large` | - | - | - | - | - | 미측정 |
| `voyage-4` | - | - | - | - | - | 미측정 |
| `voyage-4-lite` | - | - | - | - | - | 미측정 |
| `voyage-3.5` | - | - | - | - | - | 미측정 |
| `voyage-3.5-lite` | - | - | - | - | - | 미측정 |

### 버린 대안

- OpenAI `text-embedding-3-*`: ADR 0001에서 외부 계정·제공자 수를 줄이기 위해 Anthropic이 권장하는 Voyage AI로 정해 제외했다.
- 오픈 모델 자체 호스팅(BGE-M3 등): V1 청크 규모에서는 GPU·추론 서버 운영 부담이 API 종량제 비용보다 크다.

## Consequences

- 쉬워지는 것: `evals.compare_embeddings` 한 명령으로 DB 없이 5개 후보 모델의 한국어 검색 품질과 지연을 같은 조건에서 비교할 수 있다. `embedding_model` 컬럼 덕분에 모델 교체 시 DB 마이그레이션이 필요 없다.
- 어려워지는 것: Voyage API 키 없이는 이 ADR을 승인할 수 없다. 운영 중에 모델을 바꾸면 공통 지식(`scripts.ingest_knowledge`)과 가족 지식(server 재upsert)을 모두 새 모델로 다시 색인해야 한다.
- 후속 작업: 오너가 Voyage API 키로 `evals.compare_embeddings`를 실행해 결과를 채우고, 최종 모델을 `app/config.py`·`.env.example`에 반영한 뒤 이 ADR을 `승인`으로 변경한다 (refs #31).
