import logging

# uvicorn은 자기 로거만 설정한다. 출구를 여기 한 곳에만 두어 같은 줄이 두 번 나오지 않게 한다.
# 다른 라이브러리는 WARNING부터 나온다. httpx의 INFO에는 요청 주소가 있어 켜지 않는다
logging.basicConfig(format="%(levelname)s %(name)s %(message)s")
logging.getLogger("app").setLevel(logging.INFO)
