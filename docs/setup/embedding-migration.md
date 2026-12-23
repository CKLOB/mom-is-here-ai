# 임베딩 모델 전환과 되돌리기 (#168)

`embeddinggemma-2`(AI Hub)에서 `sionic-ai/comsat-embed-ko-8b-preview`(OpenGateway)로 옮기는 순서다. 결정은 [ADR 0009](../adr/0009-embedding-migration.md)에 있다. 옛 벡터 삭제와 AI Hub 키 제거는 이 문서에 없다.

**지금 운영 상태:** 2026-12-23 22:12에 새 모델(2048차원)로 전환했다. 공통 지식 25행은 두 모델의 벡터를 모두 갖고 있고, 가족 지식은 전환할 때 0행이었다. 아래의 전환 전 절차는 다음 모델로 옮길 때 쓰려고 남긴다. 문제가 생기면 [되돌리기](#되돌리기)를 따른다.

운영 명령은 서버의 `~/mom-is-here-server`에서 bash로 실행한다. 아래의 `DC`는 먼저 이렇게 정의해 둔다.

```sh
DC() { docker compose -f docker-compose.prod.yml "$@"; }
```

임베딩 설정 8개는 서버의 `.env`에서 `AI_`로 시작하는 이름으로 바꾼다. `.ai-hub.env`에 적으면 적용되지 않는다. 키(`OPENGATEWAY_API_KEY`, `AI_HUB_API_KEY`)는 그대로 `.ai-hub.env`에 둔다. 이 방법은 [server PR #263](https://github.com/CKLOB/mom-is-here-server/pull/263)이 운영에 배포된 뒤에만 된다. 서버의 `docker-compose.prod.yml`에 `AI_EMBEDDING_PROVIDER`가 없으면 아직 배포되지 않은 것이다.

이름은 두 가지다. `.env`에는 `AI_EMBEDDING_MODEL`처럼 `AI_`를 붙여 쓴다. 컨테이너 안과 `exec -e`에서는 `EMBEDDING_MODEL`처럼 `AI_` 없이 쓴다.

`.env`를 고치기 전에 백업한다. 백업에는 비밀값이 들어 있으므로 커밋하거나 다른 곳으로 옮기지 않는다.

```sh
# step: env-backup
mkdir -p backups
install -m 600 .env "backups/env-$(date +%Y%m%d-%H%M%S)"
```

고친 값은 `DC up -d ai`로 컨테이너를 다시 만들어야 적용된다. 이때 진행 중인 통화가 끊기므로 통화가 없을 때 한다.

## 켜기 전

1. [배포 전 백업](#배포-전-백업)을 끝낸다.
2. 새 이미지를 배포하고 [배포 뒤 확인](#키를-바꾸는-배포의-범위와-배포-뒤-확인)을 한다. 키를 바꾸는 배포는 여기까지다. 아래 3번과 4번은 새 벡터를 채우기 전에 끝낸다.
3. 두 모델을 비교한다. 로컬 `.env`에 `OPENGATEWAY_API_KEY`와 `AI_HUB_API_KEY`를 넣고 실행한다. AI Hub 임베딩을 29번 부르고, 이 횟수는 운영의 하루 한도에서 빠진다.

   ```sh
   uv run python -m evals.embedding_migration --dry-run
   uv run python -m evals.embedding_migration
   ```

   옛 모델(`embeddinggemma-2`)의 기준은 hit@5 1.000, MRR 0.982다. 새 모델이 이보다 떨어지면 멈춘다. 4096차원이 뚜렷이 나으면 아래의 2048을 모두 4096으로 바꾼다.

4. [보내는 내용](../policy/reply-model-data.md)을 개인정보처리방침에 넣는다.

### 배포 전 백업

배포하는 순간 기본 키가 바뀌므로 배포 직전에 한다. 덤프에는 가족 지식 원문이 들어 있다. 다른 곳으로 옮기지 않고, 필요 없어지면 지운다. `backups/`는 server 레포의 `.gitignore`에 없으므로 커밋하지 않게 주의한다.

1. 지금 도는 이미지에 태그를 붙여 둔다. 되돌릴 때 쓴다. 태그가 없으면 CD의 `docker image prune -f`가 배포 직후 지운다.

   ```sh
   # step: old-image
   docker tag "$(docker inspect --format '{{.Image}}' "$(DC ps -q ai)")" ghcr.io/cklob/mom-is-here-ai:before-embedding-migration
   docker image ls ghcr.io/cklob/mom-is-here-ai
   ```

2. AI DB를 백업하고 모델별 행 수를 적는다.

   ```sh
   # step: backup
   backup="backups/ai-db-$(date +%Y%m%d-%H%M%S).dump"
   counts="SELECT 'common', embedding_model, count(*) FROM knowledge_chunks GROUP BY 2
   UNION ALL SELECT 'family', embedding_model, count(*) FROM family_knowledge_items GROUP BY 2
   ORDER BY 1, 2"
   (
     umask 077
     mkdir -p backups
     DC exec -T ai-db sh -c 'pg_dump -Fc -U "$POSTGRES_USER" -d "$POSTGRES_DB"' > "$backup"
     DC exec -T ai-db sh -c 'psql -At -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<<"$counts" > backups/ai-db-counts.txt
   )
   ls -l "$backup" backups/ai-db-counts.txt
   cat backups/ai-db-counts.txt
   ```

   괄호 안의 `umask`는 이 백업에만 적용되고 터미널에 남지 않는다. 두 파일은 소유자만 읽을 수 있다.

3. 백업을 별도 임시 컨테이너에 복원해 행 수를 비교한다. 운영 DB에는 쓰지 않는다. 같은 터미널에서 이어서 실행한다.

   ```sh
   # step: restore-check
   docker run -d --name ai-db-restore-check -e POSTGRES_PASSWORD="$(openssl rand -hex 16)" pgvector/pgvector:pg17
   until docker exec ai-db-restore-check pg_isready -q -h localhost -U postgres; do sleep 1; done
   docker exec -i ai-db-restore-check pg_restore --exit-on-error --no-owner -U postgres -d postgres < "$backup"
   docker exec -i ai-db-restore-check psql -At -U postgres <<<"$counts" | diff backups/ai-db-counts.txt - && echo "행 수가 같다"
   docker rm -f -v ai-db-restore-check
   ```

   `행 수가 같다`가 나오지 않으면 배포하지 않는다. 백업과 세기 사이에 누가 저장했으면 다를 수 있다. 그때는 2번부터 다시 한다.

### 키를 바꾸는 배포의 범위와 배포 뒤 확인

이 배포는 가족 지식의 기본 키만 바꾼다. `EMBEDDING_NEXT_MODEL`은 비워 둔다. 저장하는 벡터와 검색하는 모델은 그대로고, 임베딩하려고 OpenGateway로 보내는 것도 없다. [새 벡터 채우기](#새-벡터-채우기)는 개인정보처리방침에 내용을 넣은 뒤 따로 한다.

배포한 뒤 바로 확인한다. DB는 읽기 전용으로 연다.

```sh
# step: after-deploy
DC exec -T ai sh -c 'echo "EMBEDDING_NEXT_MODEL=[$EMBEDDING_NEXT_MODEL]"'
DC exec -T -e PGOPTIONS='-c default_transaction_read_only=on' ai-db sh -c 'psql -At -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<'SQL'
SELECT pg_get_constraintdef(oid) FROM pg_constraint
WHERE conrelid = 'family_knowledge_items'::regclass AND contype = 'p';
SQL
DC exec -T -e PGOPTIONS='-c default_transaction_read_only=on' ai-db sh -c 'psql -At -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<'SQL' | diff backups/ai-db-counts.txt - && echo "행 수가 백업 전과 같다"
SELECT 'common', embedding_model, count(*) FROM knowledge_chunks GROUP BY 2
UNION ALL SELECT 'family', embedding_model, count(*) FROM family_knowledge_items GROUP BY 2
ORDER BY 1, 2;
SQL
```

- `EMBEDDING_NEXT_MODEL=[]`이 나와야 한다.
- 키는 `PRIMARY KEY (family_id, item_id, embedding_model)`이어야 한다.
- `행 수가 백업 전과 같다`가 나와야 한다. `family` 수만 조금 다르면 그사이 사용자가 저장하거나 삭제했는지 server 로그로 확인한다. 그런 일이 없었거나 `common` 수가 다르면 멈추고 원인을 찾는다.

저장과 삭제도 확인하려면 앱의 시험용 가족으로 가족 지식 하나를 승인했다가 지운다. 저장은 AI Hub 임베딩을 부르므로 AI Hub 하루 사용량이 남아 있어야 한다. 사용량이 없으면 저장은 503으로 실패하고 server가 나중에 다시 보낸다. 키 때문에 실패하면 500이다. 삭제는 AI Hub를 부르지 않지만, 지울 항목을 먼저 저장해야 확인할 수 있다.

## 새 벡터 채우기

1. `.env`를 백업하고 아래 값을 넣은 뒤 `DC up -d ai`를 실행한다. 나머지 5개는 비워 둔다. 비우면 지금 운영 값을 쓴다. `OPENGATEWAY_API_KEY`는 운영의 `.ai-hub.env`에 이미 있다. 이때부터 저장하는 가족 지식의 원문이 OpenGateway로 나간다.

   ```sh
   AI_EMBEDDING_NEXT_PROVIDER=opengateway
   AI_EMBEDDING_NEXT_MODEL=sionic-ai/comsat-embed-ko-8b-preview
   AI_EMBEDDING_NEXT_DIMENSIONS=2048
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
- `AI_EMBEDDING_NEXT_MODEL`을 껐다가 다시 켰으면 3번을 다시 돌린다. 꺼진 동안 고친 항목은 새 벡터가 없다.
- 채우기 시작한 뒤 차원을 바꾸지 않는다. 한 모델에 차원이 섞이면 검색이 오류로 끝난다. 바꾸려면 새 모델의 행만 지우고 처음부터 채운다.

## 하한 정하기

새 모델은 점수의 분포가 다르다. 옛 모델의 값(공통 0.7, 가족 0.5)을 그대로 쓰면 맞는 글이 많이 빠진다. 지어낸 문장으로 재서 아래 값으로 정했다 ([#168](https://github.com/CKLOB/mom-is-here-ai/issues/168)의 댓글).

| `.env` 이름 | 값 | 이 값에서 남는 맞는 글 |
|---|---|---|
| `AI_KNOWLEDGE_MIN_SCORE` | `0.30` | 한국어 28/28, 영어 16/16, 일본어 16/16 (평가 문항과 그 번역) |
| `AI_FAMILY_MIN_SCORE` | `0.35`(잠정) | 한국어 22/24, 영어 10/10, 일본어 8/10 |

가족 값은 지어낸 글 12개로만 잰 잠정값이다. 실제 글이 쌓이면 다시 정한다.

### 공통 하한을 0.30으로 정한 근거

처음에는 0.40으로 계획했다. 짧은 말투의 질문으로 다시 재고 0.30으로 낮췄다. 아래 두 측정은 질문이 다르므로 수를 합치지 않는다. 질문은 모두 지어낸 문장이다.

짧은 말투의 질문 (2026-12-23, 운영 DB, 읽기 전용):

| 하한 | 맞는 글이 남은 질문 | 무관한 말이 통과 |
|---|---|---|
| 0.40 | 43/58 | 0/35 |
| 0.35 | 48/58 | 0/35 |
| 0.30 | 52/58 | 1/35 |

0.40이면 "튀김하다 불났어"(0.39)와 "두꺼비집 내려갔어"(0.32)에서 안내 글이 빠진다.

평가 문항과 그 번역 (로컬, 한국어 / 영어 / 일본어):

| 하한 | 맞는 글이 남은 질문 | 무관한 말이 통과 | 지식에 없는 생활 질문이 통과 (한국어) |
|---|---|---|---|
| 0.40 | 27/28, 15/16, 15/16 | 1/24, 0/12, 0/12 | 1/10 |
| 0.30 | 28/28, 16/16, 16/16 | 2/24, 2/12, 2/12 | 4/10 |

영어와 일본어의 "무관한 말" 12개에는 카레, 단추처럼 지식에 없는 생활 질문도 섞여 있다. 한국어의 24개에는 다른 언어 문장이 2개 있다.

- 고른 이유: 화재나 차단기 같은 급한 질문에서 안내 글이 빠지는 것이, 관련이 적은 글이 조금 더 들어오는 것보다 나쁘다.
- 단점: "전기밥솥 고장났어"처럼 지식에 없는 생활 질문에 비슷한 글이 붙을 수 있다. 그래서 실제 답이 나빠지는지는 재지 않았다.

### 다시 재는 방법

- 공통: 이미지에는 `evals`가 없다. 로컬 pgvector에 새 모델로 공통 지식을 색인하고 `EMBEDDING_*`을 새 모델로 둔 채 `uv run python -m evals.search_live`를 돌린다. 정답 청크의 최저 점수와 범위 밖 질문의 점수 사이로 `KNOWLEDGE_MIN_SCORE`를 정한다 ([ADR 0005](../adr/0005-embedding-model.md)의 방법).
- 가족: 평가 문항이 없다. 로컬에 지어낸 가족 지식을 저장하고 `/v1/knowledge/search`가 돌려주는 `score`를 맞는 질문과 무관한 질문으로 견줘 `FAMILY_MIN_SCORE`를 정한다. 실제 가족의 글을 쓰지 않는다.

## 전환

전환 직전에 `DC exec ai python -m scripts.backfill_family_embeddings`를 한 번 더 돌린다. 출력에서 두 모델의 행 수가 같은지 본다. 다르면 다시 돌리고, 같아질 때까지 전환하지 않는다.

`.env`를 백업하고 아래 8개를 함께 고친 뒤 `DC up -d ai`를 한 번 실행한다. `AI_EMBEDDING_MODEL`만 고치면 두 모델이 같아져 앱이 시작하지 않는다.

| `.env` 이름 | 전환 | 되돌리기 |
|---|---|---|
| `AI_EMBEDDING_PROVIDER` | `opengateway` | `ai_hub` |
| `AI_EMBEDDING_MODEL` | `sionic-ai/comsat-embed-ko-8b-preview` | `embeddinggemma-2` |
| `AI_EMBEDDING_DIMENSIONS` | `2048` | `768` |
| `AI_EMBEDDING_NEXT_PROVIDER` | `ai_hub` | `opengateway` |
| `AI_EMBEDDING_NEXT_MODEL` | `embeddinggemma-2` | `sionic-ai/comsat-embed-ko-8b-preview` |
| `AI_EMBEDDING_NEXT_DIMENSIONS` | `768` | `2048` |
| `AI_KNOWLEDGE_MIN_SCORE` | `0.30` | `0.7` |
| `AI_FAMILY_MIN_SCORE` | `0.35`(잠정) | `0.5` |

전환한 뒤에는 옛 모델이 "다음 모델" 자리에 있어서, 새로 저장한 항목도 옛 벡터를 갖는다. 그래서 설정만 되돌리면 된다. `AI_HUB_API_KEY`는 지우지 않는다.

확인: 채팅에서 공통 지식과 가족 지식이 출처로 나오는지 본다. 로그의 `OpenGateway embedding status=200`과 `duration_ms`를 본다. `status=402`는 잔액 부족이다. 검색이 실패하면 채팅과 통화는 지식 없이 답한다.

전환 직후에 두 모델의 가족 지식 행 수도 비교한다.

```sh
# step: after-switch
DC exec -T -e PGOPTIONS='-c default_transaction_read_only=on' ai-db sh -c 'psql -At -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<'SQL'
SELECT embedding_model, count(*) FROM family_knowledge_items GROUP BY 1 ORDER BY 1;
SQL
```

새 모델이 적으면 전환 직전에 저장한 글의 새 벡터가 빠진 것이다. 그 글은 검색되지 않는다. 채우는 동안의 값을 이 명령에만 주고 채운다. `.env`는 고치지 않는다. 옛 모델의 행에서 글을 읽어 빠진 새 벡터만 만들므로 OpenGateway만 부르고 AI Hub는 부르지 않는다.

```sh
# step: fill-after-switch
DC exec -e EMBEDDING_PROVIDER=ai_hub \
  -e EMBEDDING_MODEL=embeddinggemma-2 \
  -e EMBEDDING_DIMENSIONS=768 \
  -e EMBEDDING_NEXT_PROVIDER=opengateway \
  -e EMBEDDING_NEXT_MODEL=sionic-ai/comsat-embed-ko-8b-preview \
  -e EMBEDDING_NEXT_DIMENSIONS=2048 \
  ai python -m scripts.backfill_family_embeddings
```

## 되돌리기

1. 아직 새 모델로 도는 동안 `DC exec ai python -m scripts.backfill_family_embeddings`를 돌려 빠진 옛 벡터를 채운다. OpenGateway 장애로 급하면 건너뛴다. 이 명령은 AI Hub를 부르므로 AI Hub 한도가 남아 있어야 한다.
2. `.env`를 백업하고 위 표의 "되돌리기" 값 8개를 함께 넣은 뒤 `DC up -d ai`를 실행한다.

### 이전 이미지로 되돌리기

새 이미지가 한 번 뜨면 기본 키가 `(family_id, item_id, embedding_model)`로 바뀐다. 이전 이미지는 이 키에서 검색과 삭제는 하지만 가족 지식을 저장하지 못한다(PUT이 500). 그래서 키도 되돌린다. 백업은 복원하지 않는다. 복원하면 백업한 뒤에 동의를 철회해 지운 글이 되살아난다.

순서는 **설정 → ai 멈춤 → 행 수 확인 → SQL → 이전 이미지 실행**이다.

1. 설정을 되돌린다. `AI_EMBEDDING_NEXT_MODEL`을 켠 적이 없으면 건너뛴다. 새 모델로 전환했으면 위의 "되돌리기"를 먼저 끝내 `AI_EMBEDDING_MODEL`을 `embeddinggemma-2`로 돌린다. 그다음 `.env`에서 `AI_EMBEDDING_NEXT_MODEL`을 비운다. 이 값은 컨테이너를 다시 만들 때 적용된다.
2. ai를 멈춘다. 멈추지 않으면 SQL을 돌린 뒤 새 이미지가 다시 뜨면서 키를 또 바꿀 수 있다.

   ```sh
   # step: stop
   DC stop ai
   ```

3. 지우기 전에 행 수를 확인한다. 읽기만 한다. `embeddinggemma-2`는 이전 이미지가 쓸 `EMBEDDING_MODEL`이다. 다르면 3번과 4번의 이름을 모두 바꾼다.

   ```sh
   # step: count
   DC exec -T ai-db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<'SQL'
   SELECT embedding_model, count(*) FROM family_knowledge_items GROUP BY 1 ORDER BY 1;
   SELECT count(*) AS items,
          count(*) FILTER (WHERE has_current) AS items_with_current_model,
          coalesce(sum(others) FILTER (WHERE has_current), 0) AS rows_to_delete,
          count(*) FILTER (WHERE NOT has_current) AS items_without_current_model
   FROM (
     SELECT bool_or(embedding_model = 'embeddinggemma-2') AS has_current,
            count(*) FILTER (WHERE embedding_model <> 'embeddinggemma-2') AS others
     FROM family_knowledge_items GROUP BY family_id, item_id
   ) AS item;
   SQL
   ```

   - 다음 모델을 켠 적이 없으면 `rows_to_delete`와 `items_without_current_model`이 모두 0이다.
   - `items_without_current_model`이 0이 아니면 멈춘다. 그 항목은 현재 모델의 벡터가 없어 이전 이미지에서 검색되지 않는다. 아래처럼 ai를 다시 띄우고 옛 벡터를 채운 뒤 2번부터 다시 한다. 급하면 그대로 진행한다. 4번은 이런 항목의 행을 지우지 않으므로 글은 남고, server가 다시 저장하면 검색된다.

   설정은 이미 `embeddinggemma-2`로 돌아가 있다. 그래서 전환했을 때의 값을 채우는 명령에만 준다. `.env`는 고치지 않는다. 이 명령은 AI Hub를 부르므로 AI Hub 한도가 남아 있어야 한다.

   ```sh
   # step: fill-before-old-image
   DC up -d ai
   DC exec -e EMBEDDING_PROVIDER=opengateway \
     -e EMBEDDING_MODEL=sionic-ai/comsat-embed-ko-8b-preview \
     -e EMBEDDING_DIMENSIONS=2048 \
     -e EMBEDDING_NEXT_PROVIDER=ai_hub \
     -e EMBEDDING_NEXT_MODEL=embeddinggemma-2 \
     -e EMBEDDING_NEXT_DIMENSIONS=768 \
     ai python -m scripts.backfill_family_embeddings
   ```

4. 키를 되돌린다. 한 트랜잭션이라 중간에 실패하면 아무것도 바뀌지 않는다. 현재 모델의 행이 있는 항목에서만 다른 모델의 행을 지운다. 두 행의 글은 같으므로 글은 사라지지 않는다.

   ```sh
   # step: revert-key
   DC exec -T ai-db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<'SQL'
   BEGIN;
   LOCK TABLE family_knowledge_items IN ACCESS EXCLUSIVE MODE;
   DELETE FROM family_knowledge_items AS other
   WHERE other.embedding_model <> 'embeddinggemma-2'
     AND EXISTS (
       SELECT 1 FROM family_knowledge_items AS kept
       WHERE kept.family_id = other.family_id AND kept.item_id = other.item_id
         AND kept.embedding_model = 'embeddinggemma-2');
   ALTER TABLE family_knowledge_items
     DROP CONSTRAINT family_knowledge_items_pkey,
     ADD PRIMARY KEY (family_id, item_id);
   SELECT count(*) AS items FROM family_knowledge_items;
   SELECT pg_get_constraintdef(oid) AS key FROM pg_constraint
   WHERE conrelid = 'family_knowledge_items'::regclass AND contype = 'p';
   COMMIT;
   SQL
   ```

   `DELETE`의 수가 3번의 `rows_to_delete`와 같고, `items`가 3번의 `items`와 같고, `key`가 `PRIMARY KEY (family_id, item_id)`이고, 끝에 `COMMIT`이 나오면 된다.

5. 태그를 붙여 둔 이전 이미지를 띄운다.

   ```sh
   # step: old-image-up
   docker tag ghcr.io/cklob/mom-is-here-ai:before-embedding-migration ghcr.io/cklob/mom-is-here-ai:latest
   DC up -d --no-deps ai
   ```

6. main에서 이 변경을 되돌린다. CD는 main에 머지될 때마다 새 `latest`를 받는다. 되돌리지 않으면 다음 배포에서 새 이미지가 다시 뜨고 키가 다시 바뀐다. 그때는 2번부터 다시 한다. 키가 다시 바뀌어도 행은 그대로다.

그사이 요청:

- 2번부터 5번까지 ai가 멈춰 있어 채팅, 통화, 검색이 모두 실패한다.
- 가족 지식의 저장과 삭제도 실패하지만 사라지지 않는다. server가 작업을 DB에 쌓아 두고 성공할 때까지 가족마다 순서대로 다시 보낸다(`FamilyKnowledgeIndexWorker`). ai가 뜨면 이어서 처리된다.
- 키를 되돌리지 않고 이전 이미지만 띄우면 저장이 계속 실패하고, 같은 가족의 뒤에 쌓인 삭제(동의 철회 포함)도 함께 밀린다. 4번을 건너뛰지 않는다.
