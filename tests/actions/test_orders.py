import time

import pytest

from app.actions.orders import is_clear


@pytest.mark.parametrize("word", ["ㅇㅇ ", "ㅇㅋ ", "응응 ", "하하 ", "취소 해 ", "haha "])
def test_repeated_small_talk_is_checked_quickly(word: str) -> None:
    started = time.process_time()

    assert not is_clear(word * 20 + "우유가 없네")

    assert time.process_time() - started < 0.2
