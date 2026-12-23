# 임베딩 모델 전환과 되돌리기 (#168)

`embeddinggemma-2`(AI Hub)에서 `sionic-ai/comsat-embed-ko-8b-preview`(OpenGateway)로 옮기는 순서다. 결정은 [ADR 0009](../adr/0009-embedding-migration.md)에 있다. 옛 벡터 삭제와 AI Hub 키 제거는 이 문서에 없다.

운영 명령은 서버의 `~/mom-is-here-server`에서 실행한다. 아래에서 `DC`는 `docker compose -f docker-compose.prod.yml`이다. `.ai-hub.env`를 고치면 `DC up -d ai`로 컨테이너를 다시 만들어야 적용된다. 단, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`는 server 레포의 `docker-compose.prod.yml`에 고정돼 있어 `.ai-hub.env`로 바뀌지 않는다.

## 켜기 전

1. 두 모델을 비교한다. 로컬 `.env`에 `OPENGATEWAY_API_KEY`와 `AI_HUB_API_KEY`를 넣고 실행한다. AI Hub 임베딩을 29번 부르고, 이 횟수는 운영의 하루 한도에서 빠진다.

   ```sh
   uv run python -m evals.embedding_migration --dry-run
   uv run python -m evals.embedding_migration
   ```

   지금 모델의 기준은 hit@5 1.000, MRR 0.982다. 새 모델이 이보다 떨어지면 멈춘다. 4096차원이 뚜렷이 나으면 아래의 2048을 모두 4096으로 바꾼다.

2. [보내는 내용](../policy/reply-model-data.md)을 개인정보 안내에 넣는다.
3. AI DB를 `pg_dump -Fc`로 백업하고 `pg_restore -l`로 확인한다.
4. 새 이미지를 배포한다. 앱이 시작하면서 가족 지식의 기본 키를 바꾼다. 설정이 비어 있으면 다른 동작은 바뀌지 않는다.

## 새 벡터 채우기

1. `.ai-hub.env`에 넣고 컨테이너를 다시 만든다. 이때부터 저장하는 가족 지식의 원문이 OpenGateway로 나간다.

   ```sh
   OPENGATEWAY_API_KEY=<키>
   EMBEDDING_NEXT_MODEL=sionic-ai/comsat-embed-ko-8b-preview
   EMBEDDING_NEXT_PROVIDER=opengateway
   EMBEDDING_NEXT_DIMENSIONS=2048
   ```

2. 공통 지식을 새 모델로 한 번 더 색인한다. 옛 벡터는 그대로 남는다.

   ```sh
   DC exec -e EMBEDDING_PROVIDER=opengateway \
     -e EMBEDDING_MODEL=sionic-ai/comsat-embed-ko-8b-preview \
     -e EMBEDDING_DIMENSIONS=2048 -e EMBEDDING_NEXT_MODEL= \
     ai python -m scripts.ingest_knowledge
   ```

3. 가족 지식을 채운다. 다시 돌려도 안전하다. 빠진 항목만 채우고, 그사이 지워지거나 고쳐진 항목은 건너뛴다.

   ```sh
   DC exec ai python -m scripts.backfill_family_embeddings
   ```

4. 두 모델의 행 수가 같은지 확인한다. 가족 지식은 3번이 출력한다. 다르면 3번을 다시 돌린다.

   ```sql
   SELECT embedding_model, count(*) FROM knowledge_chunks GROUP BY 1;
   SELECT embedding_model, count(*) FROM family_knowledge_items GROUP BY 1;
   ```

이 기간에 지킬 것:

- `knowledge/*.md`를 고치면 두 모델로 모두 색인한다. 스크립트는 `EMBEDDING_MODEL`만 색인한다.
- 로그에 `다음 모델의 가족 지식 벡터를 넣지 못했다`가 나오면 3번을 다시 돌린다. 저장 자체는 성공한 것이다.
- `EMBEDDING_NEXT_MODEL`을 껐다가 다시 켰으면 3번을 다시 돌린다. 꺼진 동안 고친 항목은 새 벡터가 없다.
- 채우기 시작한 뒤 차원을 바꾸지 않는다. 한 모델에 차원이 섞이면 검색이 오류로 끝난다. 바꾸려면 새 모델의 행만 지우고 처음부터 채운다.

## 하한 정하기

새 모델은 점수의 분포가 다르다. 지금 값(공통 0.7, 가족 0.5)을 그대로 쓰지 않는다.

- 공통: 이미지에는 `evals`가 없다. 로컬 pgvector에 새 모델로 공통 지식을 색인하고 `EMBEDDING_*`을 새 모델로 둔 채 `uv run python -m evals.search_live`를 돌린다. 정답 청크의 최저 점수와 범위 밖 질문의 점수 사이로 `KNOWLEDGE_MIN_SCORE`를 정한다 ([ADR 0005](../adr/0005-embedding-model.md)의 방법).
- 가족: 평가 문항이 없다. 로컬에 지어낸 가족 지식을 저장하고 `/v1/knowledge/search`가 돌려주는 `score`를 맞는 질문과 무관한 질문으로 견줘 `FAMILY_MIN_SCORE`를 정한다. 실제 가족의 글을 쓰지 않는다.

## 전환

server 레포의 `docker-compose.prod.yml`과 `.ai-hub.env`를 함께 고치고 컨테이너를 한 번에 다시 만든다. 한쪽만 고치면 두 모델이 같아져 앱이 시작하지 않는다.

| 설정 | 위치 | 전환 | 되돌리기 |
|---|---|---|---|
| `EMBEDDING_PROVIDER` | compose | `opengateway` | `ai_hub` |
| `EMBEDDING_MODEL` | compose | `sionic-ai/comsat-embed-ko-8b-preview` | `embeddinggemma-2` |
| `EMBEDDING_DIMENSIONS` | compose | `2048` | `768` |
| `EMBEDDING_NEXT_PROVIDER` | `.ai-hub.env` | `ai_hub` | `opengateway` |
| `EMBEDDING_NEXT_MODEL` | `.ai-hub.env` | `embeddinggemma-2` | `sionic-ai/comsat-embed-ko-8b-preview` |
| `EMBEDDING_NEXT_DIMENSIONS` | `.ai-hub.env` | `768` | `2048` |
| `KNOWLEDGE_MIN_SCORE` | `.ai-hub.env` | 새로 정한 값 | `0.7` |
| `FAMILY_MIN_SCORE` | `.ai-hub.env` | 새로 정한 값 | `0.5` |

전환한 뒤에는 옛 모델이 "다음 모델" 자리에 있어서, 새로 저장한 항목도 옛 벡터를 갖는다. 그래서 설정만 되돌리면 된다. `AI_HUB_API_KEY`는 지우지 않는다.

확인: 채팅에서 공통 지식과 가족 지식이 출처로 나오는지 본다. 로그의 `OpenGateway embedding status=200`과 `duration_ms`를 본다. `status=402`는 잔액 부족이다. 검색이 실패하면 채팅과 통화는 지식 없이 답한다.

## 되돌리기

1. 아직 새 모델로 도는 동안 `DC exec ai python -m scripts.backfill_family_embeddings`를 돌려 빠진 옛 벡터를 채운다. OpenGateway 장애로 급하면 건너뛴다. 이 명령은 AI Hub를 부르므로 AI Hub 한도가 남아 있어야 한다.
2. 위 표의 "되돌리기" 값을 넣고 컨테이너를 다시 만든다.

### 이전 이미지로 되돌리기

이전 이미지는 바뀐 키에서 가족 지식을 저장하지 못한다(PUT이 500). 먼저 위 순서로 `embeddinggemma-2`로 되돌리고, 백업한 뒤 컨테이너를 멈추고 키를 되돌린다. 새 이미지를 다시 띄우면 키가 다시 바뀐다.

```sql
BEGIN;
-- 옛 벡터가 있는 항목의 새 벡터만 지운다. 글은 옛 행에 남는다
DELETE FROM family_knowledge_items AS n
WHERE n.embedding_model <> 'embeddinggemma-2'
  AND EXISTS (
    SELECT 1 FROM family_knowledge_items AS o
    WHERE o.family_id = n.family_id AND o.item_id = n.item_id
      AND o.embedding_model = 'embeddinggemma-2');
ALTER TABLE family_knowledge_items
  DROP CONSTRAINT family_knowledge_items_pkey,
  ADD PRIMARY KEY (family_id, item_id);
COMMIT;
```
