"""가족 지식 원문으로 EMBEDDING_NEXT_MODEL의 빈 벡터를 채운다 (#168). 다시 돌려도 안전하다.

원문이 다음 모델의 제공자로 나간다. 돌리기 전에 docs/setup/embedding-migration.md를 읽는다.
"""

import sys

import psycopg

from app.config import get_settings
from app.knowledge.embedding import get_next_embedder
from app.knowledge.service import backfill_family, ensure_schema


def main() -> int:
    settings = get_settings()
    embed = get_next_embedder(settings)
    if embed is None:
        print("EMBEDDING_NEXT_MODEL이 비어 있어 채울 모델이 없습니다.")
        return 1
    model, next_model = settings.embedding_model, settings.embedding_next_model
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:
        ensure_schema(conn)
        conn.commit()
        filled, skipped = backfill_family(conn, embed, model, next_model)
        counts = conn.execute(
            "SELECT embedding_model, count(*) FROM family_knowledge_items GROUP BY 1 ORDER BY 1"
        ).fetchall()
    print(f"{next_model} 벡터 {filled}건을 채웠습니다. 그사이 바뀌어 건너뛴 항목 {skipped}건.")
    print("모델별 가족 지식:", ", ".join(f"{name} {count}건" for name, count in counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
