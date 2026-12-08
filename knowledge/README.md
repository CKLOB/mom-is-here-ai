# 공통 생활 지식 원본 (KNW-01)

이 폴더의 `*.md` 하나가 출처 하나다. `README.md`는 색인하지 않는다.

## 형식

```markdown
---
title: 한파에 수도관·보일러 배관 동파 막기
category: 주거          # 요리 · 세탁 · 청소 · 주거 · 장보기 중 하나
source_name: 행정안전부 국민재난안전포털(대한민국 정책브리핑)
source_url: https://www.korea.kr/news/healthView.do?newsId=148937121
checked_at: 2026-12-08  # 출처와 내용을 마지막으로 대조한 날짜
---

본문. 빈 줄로 문단을 나눈다.
```

- 정부·공공기관처럼 신뢰할 수 있는 공개 출처만 쓴다.
- `source_url`은 기관 홈페이지 첫 화면이 아니라 본문 내용이 실린 상세 페이지다. 본문의 모든 문장은 그 페이지로 확인할 수 있어야 한다.
- 본문은 출처를 읽고 직접 요약해 쓴다. 출처 문장을 그대로 옮기지 않는다.

## 갱신 절차

1. 출처를 다시 읽고 본문을 고친다. 내용이 바뀌지 않았어도 대조했으면 `checked_at`을 오늘 날짜로 바꾼다.
2. 출처가 사라졌거나 내용이 틀렸으면 파일을 고치거나 지운다.
3. 청크 id(`<파일 이름>#<순번>`)가 바뀌면 `evals/questions.jsonl`의 정답 청크(`chunks`)도 고친다. `chunks`가 빈 문항은 믿을 만한 공개 출처를 찾지 못한 문항이라 검색 평가에서 빠진다.
4. `uv run pytest tests/test_knowledge_sources.py tests/test_eval_cases.py`로 형식과 정답 청크 id를 확인하고 PR을 올린다.
5. 머지 뒤 대상 환경의 `DATABASE_URL`·`VOYAGE_API_KEY`로 `uv run python -m scripts.ingest_knowledge`를 실행한다. 바뀐 청크는 덮어쓰고 지운 파일의 청크는 삭제한다.

`checked_at`이 6개월보다 오래된 파일은 위 절차로 다시 확인한다.
