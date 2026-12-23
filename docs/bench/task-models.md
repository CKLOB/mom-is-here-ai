# 구조화 출력·짧은 문구 모델 비교 절차 (#168)

`TASK_MODEL`과 `CLONE_MODEL`을 켜기 전에 후보 모델을 앱과 같은 경로로 잰다. 결과는 아직 없다.

## 실행

```bash
# 계획과 최대 비용만 보기 (키 없이 된다)
uv run python -m evals.task_models --dry-run

# gpt-6-luna, 25문항을 3번씩
uv run python -m evals.task_models

# 지금 모델(AI Hub)과 비교. 문항마다 한 번만 부른다
uv run python -m evals.task_models --baseline --features briefing nag

# 요리 추천에서 쓴 재료와 음식이 아닌 재료를 가려내는지만 (#269)
# 요리가 비는 문제는 3번으로 놓칠 수 있어 더 많이 부른다. 앱이 다시 만들어 가린 것은 평균 호출 수로 본다
uv run python -m evals.task_models --features recipe --runs 10

# 다른 모델
uv run python -m evals.task_models --models openai/gpt-6-luna x/new --price x/new=0.2,0.8
```

- 키는 `.env`나 환경변수 `OPENGATEWAY_API_KEY`, `AI_HUB_API_KEY`로만 넣는다. 없으면 건너뛴다.
- `--baseline`은 운영과 AI Hub 하루 한도를 나눠 쓴다. 필요한 기능만 고른다. 25문항을 모두 재면 최대 50번 부른다.
- 비용 상한은 `--max-cost`(기본 0.3달러), 시간 상한은 `--max-seconds`(기본 600초)다.
- 입력은 모두 지어낸 것이다. 실제 사용자나 부모의 말을 넣지 않는다.
- 결과는 `.gitignore`에 있는 `out/task_models/<시각>/`의 `report.md`와 `results.json`(출력 원문)에 쓴다. 실패가 있거나 상한에 닿으면 종료 코드가 1이다.

## 읽는 법

| 항목 | 뜻 |
|---|---|
| 성공 | 응답이 스키마에 맞고 앱의 안전 필터를 지났다. 팁 판정처럼 실패해도 기본값으로 답하는 기능의 실패도 센다 |
| 기대대로 | 분명히 틀린 결과(위험한 팁 승인, 빈 레시피 등)가 아니다. 문장이 좋은지는 `results.json`을 사람이 읽는다 |
| 외국어 섞임 | 한글이 있는 글에 외국어나 코드가 섞였다. `g` 같은 정상 표현도 걸릴 수 있다 |
| 평균 호출 수 | 1보다 크면 쓸 수 없는 답을 다시 만든 것이다 |
| 시간 | 다시 만든 시간까지 더한 값. 앱은 지금 모델로 넘어갈 수 있으면 아래 상한까지만 기다린다 |

팁 판정은 문항이 많은 `evals/tip_moderation.py`로 한 번 더 잰다. 대체 모델이 답하지 않게 AI Hub 키를 비운다.

```bash
TASK_MODEL=openai/gpt-6-luna AI_HUB_API_KEY= LLM_PROVIDER=ai_hub uv run python - < evals/tip_moderation.py
```

## 앱의 상한

지금 모델의 키가 있으면 OpenGateway를 원래 상한의 절반만 기다리고 지금 모델로 넘어간다. 짧은 작업은 5초, 요리 추천·클론 인터뷰·가이드 정리는 15초다. server가 브리핑과 잔소리를 10초, 나머지를 60초까지 기다리기 때문이다. 15초는 재지 않고 정한 값이다. 요리 추천과 프로필 초안의 p90이 이보다 길면 늘린다. 지금 모델의 키가 없으면 원래 상한(10초, 30초)을 다 쓴다.

## OpenGateway 요청 형식 (2026-12-23 확인)

- 구조화 출력은 `response_format`의 JSON Schema로 보낸다. OpenGateway 문서는 "where supported by the model"이라고 적는다 ([Chat Completions](https://opengateway.ai/docs/gateway/chat-completions)). [OpenAI의 gpt-6-luna 문서](https://developers.openai.com/api/docs/models/gpt-6-luna)는 구조화 출력, 이미지 입력, `reasoning.effort=none`을 지원한다고 적는다.
- **OpenGateway를 거친 구조화 출력은 실제로 불러 확인하지 않았다.** 거절되면 로그에 `task <스키마> fallback ... status=400`이 남는다. 첫 비교 실행에서 확인한다.
- `gpt-6-luna` 단가는 100만 토큰당 입력 $0.10, 출력 $0.50이다 ([모델 목록](https://apis.opengateway.ai/v1/models)).

## 로그

`task <스키마> answered`는 OpenGateway가 답했다는 뜻이다. `task <스키마> fallback`은 지금 모델로 넘어갔다는 뜻이고, `reason=INVALID_OUTPUT`은 답이 비었거나 스키마에 맞지 않은 것, `status=402`는 잔액 부족이다. 잔소리는 스키마가 없어 `task text`로 남는다. 내용은 남기지 않는다.
