from collections.abc import Iterator
from typing import Annotated

import psycopg
from fastapi import Depends

from app.config import SettingsDep


def get_conn(settings: SettingsDep) -> Iterator[psycopg.Connection]:
    # ponytail: 요청마다 새 연결. 트래픽이 늘면 psycopg_pool로 바꾼다
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:
        yield conn


ConnDep = Annotated[psycopg.Connection, Depends(get_conn)]
