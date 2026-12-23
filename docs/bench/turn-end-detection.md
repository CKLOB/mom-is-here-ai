# 말 끝 판단 모델 시험 절차 (#108)

통화는 지금 침묵이 1.5초 이어져야 발화를 확정한다. 짧은 침묵 뒤에 빠른 판단 모델로 "말이 끝났는지"를 확인하면 말을 끊지 않고 더 빨리 답할 수 있는지 잰다.
이 시험은 통화를 하지 않고 문장만 잰다. 통화에 넣은 판단은 기본으로 꺼져 있다.

## 통화에서 켜는 법 (#129)

**개인정보 안내가 먼저다.** 켜면 사용자가 방금 한 말의 전사가 OpenGateway(Sionic AI)로 나간다. 이용자 안내에 제공자와 처리 목적을 넣고 실기기 통화를 확인한 뒤에 켠다. 지난 대화, 이름, 식별자는 보내지 않는다.

| 환경변수 | 값 |
|---|---|
| `CALL_TURN_END` | `true`. 기본 `false` |
| `OPENGATEWAY_API_KEY` | 없으면 꺼진 것과 같다 |
| `CALL_TURN_END_THRESHOLD` | 기본 0.9. 올리면 말을 덜 끊고 더 기다린다 |

- 켜지면 `CALL_STT_SILENCE_SECS`를 쓰지 않고 STT 침묵 기준을 0.4초로 둔다.
- 0.4초 안에 답이 없거나 실패하면 덜 끝난 것으로 보고 침묵 1.5초에 답한다. 재시도하지 않는다.
- 위험한 말(불, 가스, 부상, 폭력, 자해, 구조 요청 등)은 판단 모델에 보내지 않고 바로 답한다.
- `CALL_BARGE_IN`도 켜면 AI가 말하는 중에 온 말이 끼어든 말인지도 같은 모델에 묻는다. 개인정보처리방침에는 두 목적이 모두 적혀 있다: [끼어들기](barge-in.md#판단-모델-219).
- 끄려면 `CALL_TURN_END=false`로 되돌리고 다시 시작한다.
- 통화는 `assistant_said`(시험 문장의 `prev`)를 보내지 않는다. 짧은 대답의 판단은 아래 시험 결과와 다를 수 있다.

## 미리 만드는 답 (#218)

말이 끝났다고 확정되기 전에 지식 검색과 답변 생성을 먼저 시작한다. 말 끝 판단을 꺼도 쓴다. 끄려면 `CALL_EARLY_ANSWER=false`로 두고 다시 시작한다. 답변을 AI Hub로만 만들면(`LLM_PROVIDER=ai_hub`, `REPLY_MODEL` 비움) 켜 두어도 쓰지 않는다. 모든 사용자가 나눠 쓰는 동시 실행 자리(기본 1개)를 버릴 답이 막기 때문이다.

- 시작: 부분 전사가 0.2초 동안 그대로일 때, 또는 확정 전사가 왔을 때.
- 이어 쓰기: 확정된 말, 그 전 기록, 길이·위험 규칙이 모두 같을 때만. 낱말 끝의 쉼표와 마침표 차이만 무시한다. 물음표가 다르면 버린다.
- 소리: 말이 끝났다고 정해진 뒤에만 낸다. 음성 합성은 미리 하지 않는다. 버린 합성도 글자 수만큼 돈이 들고, 합성이 실패하면 통화의 대체 음성 상태가 바뀐다. 약 316ms를 더 줄일 수 있지만 지금은 하지 않는다.
- 상한: 한 번에 하나, 한 턴에 버리는 답 두 개. 부분 전사로 시작한 답을 하나 버리면 그 턴에는 확정 전사로만 다시 시작한다.

### 줄어드는 시간 (계산)

단계별 중앙값(#218, 2026-12-23: 판단 124, 검색 165, 첫 글자 737, 첫 문장 156, 합성 316ms)을 더한 값이다. 실제 통화로 잰 값이 아니다. 확정 전사부터 첫 소리까지다.

| 경우 | 전 | 후 | 차이 |
|---|---|---|---|
| 판단 켬, 끝났다고 함, 확정 전사에서 시작 | 1,498ms | 1,374ms | -124ms |
| 판단 켬, 끝났다고 함, 부분 전사에서 시작(확정보다 200ms 먼저) | 1,498ms | 1,174ms | -324ms |
| 판단 켬, 덜 끝났다고 하고 말이 이어지지 않음 | 2,474ms | 1,416ms | -1,058ms |
| 판단 끔(침묵 1.5초), 부분 전사에서 시작 | 1,374ms | 316ms | -1,058ms |

부분 전사에서 시작하는 줄은 마지막 부분 전사와 확정 전사가 같은 시간만큼 늦게 온다고 가정한다. 두 전사의 문장부호가 자주 다르면 첫 줄에 가까워진다. 버린 답은 연결을 닫으므로, 남은 연결이 없으면 다음 요청이 새로 연결하는 시간만큼 늦어진다.

### 늘어나는 비용 (계산)

통화 한 턴의 입력은 약 2,400토큰(`evals.reply_models`의 통화 39문항 어림값, 찾은 지식과 생활 정보 제외), 출력은 200토큰으로 본다. `openai/gpt-6-luna`(100만 토큰당 입력 0.10, 출력 0.50달러)면 답 하나가 약 0.00034달러다.

- 한 턴의 최대: 버린 답 두 개, 0.00068달러 추가(답변 생성 비용의 3배). 30턴 통화면 최대 약 0.02달러 추가다.
- 실제 증가율은 `버림`의 턴당 평균이다. 평균 0.5면 답변 생성 비용이 50% 는다. 버린 답마다 검색 임베딩도 한 번 더 부른다. 앞부분이 같은 프롬프트의 캐시 할인과 중간에 끊어 덜 나온 출력은 빼지 않았다.

실제 시간과 버린 횟수는 [단계별 로그](voice-listening-and-latency.md#3-1-파이프라인v1calls-측정)로 본다.

## 판정기

| 이름 | 내용 | 필요한 환경변수 |
|---|---|---|
| `rule` | 끝말만 보는 규칙 (기준선) | 없음 |
| `jev-omni` | Sionic AI의 `sionic-ai/jev-omni`, OpenGateway 경유 | `OPENGATEWAY_API_KEY` |
| `jev-vercel` | TypeSafe의 Jev, Vercel AI Gateway 경유 | `AI_GATEWAY_API_KEY` |
| `jev-cloudflare` | TypeSafe의 Jev, Cloudflare 경유 | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` |
| `llm` | 지금 `MAIN_MODEL`에 YES/NO로 묻기 (기준선) | `LLM_PROVIDER`에 따라 `AI_HUB_API_KEY` 또는 `ANTHROPIC_API_KEY` |

키가 없는 판정기는 `SKIP:` 이유를 출력하고 건너뛴다. 먼저 볼 것은 `jev-omni`와 `jev-vercel`이다. Cloudflare는 Vercel 대신 쓸 수 있다.

`jev-omni`와 TypeSafe의 Jev는 이름이 비슷하지만 제공자가 다르다. 같은 모델이라고 보지 않고 따로 잰다. `twigpine.com`의 OpenGateway는 다른 서비스다.

## 키 발급

- **OpenGateway**: [콘솔](https://opengateway.ai) → API Keys → Create new key. 키는 한 번만 보인다 ([문서](https://opengateway.ai/llms.txt)). 선불 잔액이 필요하다.
- **Vercel**: 대시보드 → AI Gateway → API Keys → Create API Key ([문서](https://vercel.com/docs/ai-gateway/authentication-and-byok))
- **Cloudflare**: 대시보드 → Workers AI → Use REST API에서 API 토큰을 만들고 Account ID를 복사한다 ([문서](https://developers.cloudflare.com/workers-ai/get-started/rest-api/)). 토큰에는 `Workers AI Read` 권한이 필요하다. Jev는 외부 모델이라 계정에 크레딧이 있어야 한다 ([문서](https://developers.cloudflare.com/ai-gateway/usage/rest-api/)).

키는 `.env`나 셸 환경변수로만 넣는다. 명령 인자로 주지 않는다. 출력과 결과 파일에는 키와 오류 본문이 남지 않는다.

## 실행

한국에서, 통화 서버와 비슷한 네트워크로 실행한다.

```bash
# 빠른 확인: 판정기마다 24문장, 60초 상한
uv run python -m evals.turn_end --quick

# 전체 문장
uv run python -m evals.turn_end --out out/turn_end.json

# 판정기·상한·문턱값 고르기
uv run python -m evals.turn_end --judges jev-vercel llm --max-calls 60 --max-seconds 120 --threshold 0.8
```

- 호출은 한 번에 하나씩 한다. 문장마다 모든 판정기를 차례로 불러 같은 문장을 비교한다.
- `--max-calls`는 판정기 하나의 상한이다. 총 호출 수는 판정기 수를 곱한 값이다.
- `--max-seconds`에 닿으면 새 호출을 멈춘다. 이미 보낸 호출은 끝까지 기다리므로 조금 넘을 수 있다. LLM 호출의 제한 시간은 앱 설정(AI Hub 20초)을 따른다.
- `--timeout`(기본 3초)보다 늦은 답은 모든 판정기에서 타임아웃으로 센다.
- 5번 연속 실패한 판정기는 중단하고 종료 코드 1로 끝낸다.
- 단가는 `--price jev-omni=0.126`처럼 덮어쓴다. 단위는 입력 100만 토큰당 USD다.
- 모델 버전은 `--vercel-model`, `--cloudflare-model`로 바꾼다. 별칭이 가리키는 버전은 바뀔 수 있으므로 문턱값을 정할 때는 버전이 붙은 ID를 쓴다.
- 결과는 `.gitignore`에 있는 `out/`에 저장한다. 결과 파일을 커밋하지 않는다.

## 시험 문장

`evals/turn_end.jsonl`에 지어낸 문장 187개가 있다 (ko 135, en 26, ja 26). 실제 사용자 발화를 넣지 않는다.

- `text`: 침묵이 생긴 순간까지의 전사. 문장부호가 있는 것과 없는 것이 반반이다. 끊긴 말에 마침표가 찍힌 경우도 있다.
- `prev`: 바로 앞에 AI가 한 말. "응", "삼백 그램" 같은 짧은 답은 이것이 있어야 판단할 수 있다.
- `ambiguous`: 사람마다 판단이 다를 수 있는 문장. 정확도를 따로 낸다.
- `tags`: `question` 질문, `statement` 평서, `request` 부탁, `backchannel` 짧은 대답, `filler` 머뭇거림, `connective` 연결어미로 끝남, `particle` 조사·꾸미는 말에서 끊김, `list` 목록, `number` 숫자, `echo` 되묻기, `repair` 고쳐 말하기, `emergency` 응급

정답은 한 사람이 정한 값이다. 쓰기 전에 다른 사람이 한 번 훑어보는 것이 좋다.

## 결과 읽는 법

- **말 끊김**: 덜 끝났는데 끝났다고 한 비율. 가장 중요하다. 사용자의 말을 끊는다.
- **더 기다림**: 끝났는데 아니라고 한 비율. 지금처럼 1.5초를 기다릴 뿐이라 덜 나쁘다.
- **새 연결**: 첫 요청과 실패 바로 다음 요청의 시간. p50·p90·p95에서 뺀다.
- **실패·타임아웃**: 정확도에서 빼고 따로 센다. 정확도만 보지 말고 함께 본다.
- **문턱값별**: 문턱값을 올리면 말 끊김이 줄고 더 기다림이 는다. 확률을 주는 `jev-omni`와 Jev만 나온다.
- **판정 1만 번당 비용**: 응답 `usage`의 평균 입력 토큰에 단가를 곱한 값이다. `usage`가 없으면 글자 수로 어림하고 `(추정)`을 붙인다. `llm`은 앱의 호출 함수가 `usage`를 주지 않고 단가도 확인하지 못해 `-`로 나온다.
- **절약(추정)**: 침묵 T초 뒤 판정하고, 끝났다고 하면 바로 답하고, 아니면 1.5초까지 기다린다고 가정한 값이다. 끝난 말 하나당 `1500 - T - 응답 시간`을 평균한다(0보다 작으면 0). 중간 전사가 늦게 오는 시간과 판정 뒤 사용자가 말을 잇는 경우는 들어 있지 않다. 실제 통화에서 다시 재야 한다.

## 통과 기준 (제안)

아직 합의한 기준이 아니다. 분명한 문장, 전체 실행 기준이다.

| 항목 | 제안 값 |
|---|---|
| 한국어 말 끊김 | 5% 이하 (61문장 중 3개 이하) |
| 영어·일본어 말 끊김 | 각각 12문장 중 1개 이하 |
| 한국어 더 기다림 | 30% 이하 |
| 응답 시간 p95 | 400ms 이하 |
| 실패 + 타임아웃 | 1% 이하 |
| 기준선 비교 | 말 끊김이 `rule`과 `llm`보다 높지 않음 |

문장이 적어 1~2개 차이는 우연일 수 있다. 문턱값을 이 문장으로 고르면 결과가 실제보다 좋게 나온다. 통과하면 실기기 통화에서 말 끊김을 다시 센다([음성 측정 절차 §3-3](voice-listening-and-latency.md#3-3-말-끝-판단-시간-고르기-call_stt_silence_secs)).

## API 출처 (2026-12-22 확인)

| 항목 | OpenGateway | Vercel AI Gateway | Cloudflare |
|---|---|---|---|
| 주소 | `POST https://apis.opengateway.ai/v1/decisions` | `POST https://ai-gateway.vercel.sh/typesafe/v1/systemone` | `POST https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run` |
| 모델 ID | `sionic-ai/jev-omni` | `typesafe-ai/jev` | `typesafe/jev` |
| 본문 | `model`, `state`, `questions` | `model`, `state`, `questions` | `model`, `input.state`, `input.questions` |
| 단가 (입력 100만 토큰) | $0.0126 (정가 $0.126의 90% 할인) | $0.042 | $0.042 |
| 문서 | [API](https://opengateway.ai/docs/reference/endpoints/decisions), [모델](https://opengateway.ai/models/sionic-ai/jev-omni) | [API](https://vercel.com/docs/ai-gateway/sdks-and-apis/typesafe), [모델](https://vercel.com/ai-gateway/models/typesafe-ai/jev) | [모델](https://developers.cloudflare.com/ai/models/typesafe/jev/) |

세 곳 모두 `Authorization: Bearer <키>`로 인증하고 출력 토큰은 무료다.

`jev-omni`의 데이터 처리 ([개인정보 처리방침](https://opengateway.ai/legal/privacy-policy) §2.4·§4.1):

- 요청·응답 본문을 저장하지 않는다. 호출 메타데이터는 저장한다.
- 요청·응답을 모델 학습에 쓰지 않는다.
- Sionic AI가 한국에서 운영하는 데이터센터에서 처리하고 다른 제공자로 보내지 않는다.

질문 종류는 예/아니오 확률을 주는 [`noul`](https://docs.typesafe.ai/primitives/noul)이고 세 곳이 같다. 확률은 `answers.<질문 이름>.noul`에 온다. Jev 버전 목록은 [TypeSafe 모델 문서](https://docs.typesafe.ai/models)에 있다.

문서로 확인하지 못한 것:

- 한국어·일본어 정확도와 한국에서의 응답 시간. 이 시험으로 잰다.
- Cloudflare REST 응답을 `result`로 감싸는지. 모델 문서의 예시에는 없고 [Workers AI REST 예시](https://developers.cloudflare.com/workers-ai/get-started/rest-api/)에는 있다. 도구는 둘 다 받는다.
- `jev-omni`의 버전, 바탕 모델, TypeSafe Jev와의 관계, 할인이 끝나는 날. 문서의 응답 시간 예시(질문 3개에 약 0.4초)는 보장값이 아니다.
- `MAIN_MODEL`의 단가.
- `typesafe-ai/jev`와 `typesafe/jev`가 실행 시점에 가리키는 정확한 버전. Cloudflare 문서는 1.13이라고 적는다.
