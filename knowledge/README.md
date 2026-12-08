# 공통 생활 지식 원본 (KNW-01)

이 폴더의 `*.md` 하나가 출처 하나다. `README.md`는 색인하지 않는다.

## 형식

```markdown
---
title: 겨울철 수도 동파 예방
category: 주거          # 요리 · 세탁 · 청소 · 주거 · 장보기 중 하나
source_name: 서울특별시 상수도사업본부
source_url: https://arisu.seoul.go.kr
checked_at: 2026-12-08  # 출처와 내용을 마지막으로 대조한 날짜
---

본문. 빈 줄로 문단을 나눈다.
```

- 정부·공공기관처럼 신뢰할 수 있는 공개 출처만 쓴다.
- 본문은 출처를 읽고 직접 요약해 쓴다. 출처 문장을 그대로 옮기지 않는다.

## 갱신 절차

1. 출처를 다시 읽고 본문을 고친다. 내용이 바뀌지 않았어도 대조했으면 `checked_at`을 오늘 날짜로 바꾼다.
2. 출처가 사라졌거나 내용이 틀렸으면 파일을 고치거나 지운다.
3. `uv run pytest tests/test_knowledge_sources.py`로 형식을 확인하고 PR을 올린다.
4. 머지 뒤 대상 환경의 `DATABASE_URL`·`VOYAGE_API_KEY`로 `uv run python -m scripts.ingest_knowledge`를 실행한다. 바뀐 청크는 덮어쓰고 지운 파일의 청크는 삭제한다.

`checked_at`이 6개월보다 오래된 파일은 위 절차로 다시 확인한다.
