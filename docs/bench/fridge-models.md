# 냉장고 사진 모델 비교와 켜는 절차 (#169)

`VISION_MODEL`을 켜면 냉장고 사진(`/v1/fridge`)만 OpenGateway의 그 모델이 본다. 기본은 꺼짐이다. 비교 결과는 아직 없다.

## 비교 실행

```bash
# 계획과 최대 비용만 보기 (키 없이 된다. 사진도 받지 않는다)
uv run python -m evals.fridge_models --dry-run

# 후보 네 모델, 사진 8장을 2번씩. 1~2분 걸린다고 어림한다
uv run python -m evals.fridge_models

# 지금 모델(AI Hub)도 한 번씩 잰다. 운영과 하루 한도를 나눠 쓰며 최대 16번 부른다
uv run python -m evals.fridge_models --baseline

# 다른 모델
uv run python -m evals.fridge_models --models x/new --price x/new=0.2,0.8
```

- 키는 `.env`나 환경변수 `OPENGATEWAY_API_KEY`, `AI_HUB_API_KEY`로만 넣는다. 없으면 건너뛴다.
- 비용 상한은 `--max-cost`(기본 0.5달러), 시간 상한은 `--max-seconds`(기본 300초)다. 부르기 전에 그 사진의 최대 비용을 잡아 둔다. 이미 보낸 요청은 끊지 않아 시간은 1분쯤 넘을 수 있다.
- 모델끼리는 함께 부르고, 한 모델의 사진은 차례로 보낸다.
- 결과는 `.gitignore`에 있는 `out/fridge_models/<시각>/`의 `report.md`와 `results.json`에 쓴다. 실패가 있거나 상한에 닿으면 종료 코드가 1이다.

### 후보

[모델 목록](https://apis.opengateway.ai/v1/models)에서 이미지 입력을 받고 사용 중(`active`)인 모델이다. 단가는 2026-12-23에 확인한 100만 토큰당 USD다.

| 모델 | 입력 | 출력 | 고른 이유 |
|---|---|---|---|
| `openai/gpt-6-luna` | 0.10 | 0.50 | 답변과 구조화 출력에 쓰는 모델이라 받는 곳이 늘지 않는다 |
| `openai/gpt-6.1-terra` | 1.00 | 5.00 | luna가 재료를 많이 놓칠 때 볼 윗급. 받는 곳은 같다 |
| `google/gemini-3.1-flash-lite` | 0.25 | 1.50 | 다른 회사의 싼 모델 |
| `anthropic/claude-haiku-5-5` | 0.10 | 0.50 | 다른 회사의 싼 모델 |

앱은 모든 모델에 `reasoning_effort=none`과 strict JSON Schema를 보낸다. OpenAI가 아닌 모델이 이 값을 받는지는 확인하지 않았다. 거절하면 보고서의 오류에 나온다.

## 사진

Wikimedia Commons의 공개 사진 8장이다. 사용자의 사진은 넣지 않는다. 합치면 몇 MB라 레포에 넣지 않고, 처음 실행할 때 가로 1920px 축소본(책상은 1280px)을 `out/fridge_models/photos/`에 받는다. 받다가 429가 나면 10분 뒤 다시 실행한다. 이미 받은 사진은 다시 받지 않는다.

| 이름 | 출처 | 작가 | 라이선스 |
|---|---|---|---|
| 채소 칸 | [Open crisper drawers](https://commons.wikimedia.org/wiki/File:Open_crisper_drawers.jpg) | Yoninah | CC BY-SA 4.0 |
| 음료와 가공식품 | [Food into a refrigerator](https://commons.wikimedia.org/wiki/File:Food_into_a_refrigerator_-_20111002.jpg) | Bretwa | CC0 |
| 문 쪽 소스 | [Fridge contents](https://commons.wikimedia.org/wiki/File:Fridge_contents.jpg) | Panamitsu | CC BY-SA 4.0 |
| 과일 하나 | [Empty fridge](https://commons.wikimedia.org/wiki/File:Empty_fridge.jpg) | matthew098 | CC BY-SA 3.0 |
| 포장 식품 | [Interior of an old Kenmore refrigerator-freezer](https://commons.wikimedia.org/wiki/File:2022-05-04_13_00_22_Interior_of_an_old_Kenmore_refrigerator-freezer_in_the_Franklin_Farm_section_of_Oak_Hill,_Fairfax_County,_Virginia.jpg) | Famartin | CC BY-SA 4.0 |
| 한식 반찬 | [Five different Kimchi](https://commons.wikimedia.org/wiki/File:Five_different_Kimchi.jpg) | Brücke-Osteuropa | CC0 |
| 빈 냉장고 | [0416999-2k](https://commons.wikimedia.org/wiki/File:0416999-2k.JPG) | Kshew12 | CC BY-SA 3.0 |
| 책상 | [CleancubicleSouth20050109](https://commons.wikimedia.org/wiki/File:CleancubicleSouth20050109.jpg) | AlainV | Public domain |

정답 목록은 에이전트가 사진을 보고 적었고 사람이 검수하지 않았다. 대부분 외국 냉장고라 한국 냉장고의 반찬통이나 비닐봉지를 얼마나 알아보는지는 알 수 없다.

## 읽는 법

| 항목 | 뜻 |
|---|---|
| 누락 | 분명히 보이는 재료 중 적지 않은 것. 실패한 사진은 모두 놓친 것으로 센다 |
| 지어냄 | 적은 재료 중 정답과 허용 목록에 없는 것. 이름의 말끝만 비교하므로 맞는 재료가 다른 이름으로 걸릴 수 있다. 보고서 아래의 이름 목록을 읽고 `may`에 더한다 |
| 음식 없는 사진에서 지어냄 | 빈 냉장고와 책상 사진에서 재료를 하나라도 적은 횟수 |
| 확인 필요 표시 | 적은 재료 중 `uncertain`이 참인 것. 0이면 이 모델은 표시를 쓰지 않는 것이다 |
| 표시 없이 지어냄 | 지어냈는데 `uncertain`도 아닌 것. 사용자가 그대로 믿기 쉬워 가장 나쁘다 |
| 평균 호출 수 | 1보다 크면 쓸 수 없는 답을 다시 만든 것이다 |

`uncertain`은 스키마의 필수 값이라 모델이 빼먹을 수 없다. 빠지면 그 답을 버리고 지금 모델로 넘어간다. 값이 맞는지는 위 표로 본다.

## 켜는 절차

1. 비교를 돌려 모델을 고른다. p90이 15초보다 길면 그 모델은 켜지 않는다. 앱은 15초만 기다린 뒤 지금 모델로 넘어가고, 지금 모델은 30초까지 기다린다. server의 상한은 60초다.
2. 개인정보 안내에 [사진이 나가는 곳](../policy/reply-model-data.md)을 넣는다. OpenAI가 아닌 모델을 고르면 받는 회사가 바뀌므로 그 문서부터 고친다.
3. `ai`의 환경변수에 `VISION_MODEL=openai/gpt-6-luna`(고른 모델)와 `OPENGATEWAY_API_KEY`를 넣고 다시 시작한다. 키가 없으면 서버가 뜨지 않는다.
4. 앱에서 냉장고 사진을 하나 찍고 로그에서 `task FridgeDraft answered model=...`을 확인한다. `task FridgeDraft fallback`이면 지금 모델이 답한 것이다. 이유는 `reason`과 `status`에 있다(402는 잔액 부족).

되돌리기: `VISION_MODEL`을 비우고 다시 시작한다. 요청이 켜기 전과 똑같아진다. 저장한 것이 없어 되돌릴 데이터도 없다.

## 사진의 메타데이터

- **지금은 나간다.** 이 레포와 server는 받은 사진을 그대로 넘긴다. 앱이 쓰는 expo-image-picker는 Android에서 사진을 압축한 뒤 원본의 EXIF를 다시 복사한다([소스](https://github.com/expo/expo/blob/main/packages/expo-image-picker/android/src/main/java/expo/modules/imagepicker/exporters/CompressionImageExporter.kt)). 위치까지 오는지는 기기와 권한에 따라 다르고 실기기로 확인하지 않았다.
- `VISION_MODEL`을 켜면 `app/image_metadata.py`가 위치, 기기, 시각, 글을 지운 사진을 보낸다. 넘어간 지금 모델도 지운 사진을 본다. 사진의 방향은 남긴다. 그림은 다시 압축하지 않는다.
- 구조가 깨져 지울 수 없는 사진은 OpenGateway로 보내지 않고 지금 모델이 원본을 본다.
- `VISION_MODEL`이 꺼져 있으면 지금처럼 원본이 지금 모델로 간다. 켜기 전후의 요청을 같게 하려고 바꾸지 않았다.
