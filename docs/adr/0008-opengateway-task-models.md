# 0008. 구조화 출력과 짧은 문구에도 OpenGateway 추가

- 상태: 제안
- 날짜: 2026-12-23

## Context

ADR 0007은 스트리밍 답변만 OpenGateway로 보내고 구조화 출력은 AI Hub(ADR 0006)에 남겼다. AI Hub는 하루 한도 때문에 자주 막혀 곧 그만 쓰려고 한다(#168).

## Decision

- 구조화 출력과 짧은 문구는 `TASK_MODEL`, 부모 클론 인터뷰는 `CLONE_MODEL`로 바꿀 수 있게 한다. 둘 다 기본은 꺼짐이다.
- 클론 인터뷰를 나눈 이유는 앱 사용자가 아닌 부모의 말 원문이 통째로 나가기 때문이다. 부모에게 안내한 뒤 따로 켠다.
- 실패하거나 스키마에 맞지 않으면 지금 모델로 한 번 넘어간다. 지금 모델의 키가 없으면 OpenGateway의 결과나 오류를 그대로 쓴다. 응답 검증과 안전 필터는 어느 모델이든 같다.
- 스키마는 프롬프트 대신 OpenAI의 strict JSON Schema로 강제한다.
- 냉장고 사진은 보내지 않는다. 모델을 고르면(#169) 그 설정을 `llm.complete_json`의 `gateway_model`로 넘긴다.
- 임베딩은 바꾸지 않는다. 벡터를 다시 만들어야 해서 #168에서 따로 정한다.

## Consequences

- 켜면 기능별 입력이 OpenGateway와 OpenAI로 나간다. 켜기 전에 [보내는 내용](../policy/reply-model-data.md)을 개인정보 안내에 넣는다.
- 임베딩이 AI Hub에 남아 있는 동안은 `AI_HUB_API_KEY`를 지울 수 없다. 지우면 채팅·통화·가이드가 검색을 준비하다 실패한다.
- 품질은 아직 비교하지 않았다. [비교 절차](../bench/task-models.md)를 먼저 돌린다.
