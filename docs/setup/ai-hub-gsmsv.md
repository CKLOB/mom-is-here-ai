# GSMSV AI Hub 배포 체크포인트

운영 키는 채팅이나 Git에 넣지 않는다. 운영자가 `ssh -t cklob`로 접속한 터미널에서 다음을 실행한다.

```sh
cd ~/mom-is-here-server
umask 077
read -rsp 'AI Hub key: ' AI_HUB_API_KEY; echo
printf 'AI_HUB_API_KEY=%s\n' "$AI_HUB_API_KEY" > .ai-hub.env
unset AI_HUB_API_KEY
```

키가 설정된 뒤 `LLM_PROVIDER=ai_hub`, `EMBEDDING_PROVIDER=ai_hub`, `MAIN_MODEL=flash-next`, `LIGHT_MODEL=flash-next`, `EMBEDDING_MODEL=embeddinggemma-2`, `EMBEDDING_DIMENSIONS=768`을 설정한다. 운영의 임베딩 값은 `.ai-hub.env`가 아니라 `.env`의 `AI_EMBEDDING_*`로 바꾼다 ([절차](embedding-migration.md)). `AI_BASE_URL`은 `http://ai:8000`을 유지한다. 키 만료 전에 갱신한다.

통화의 말 끝 판단 시간을 바꿀 때만 `.ai-hub.env`에 `CALL_STT_SILENCE_SECS=<초>`를 추가하고 ai 컨테이너를 다시 만든다. 범위는 0.192~3.0이고, 벗어나면 앱이 시작하지 않는다. 비우거나 없으면 ElevenLabs 기본값(1.5초)을 쓴다. 되돌리려면 그 줄을 지운다. 값은 [측정 절차](../bench/voice-listening-and-latency.md#3-3-말-끝-판단-시간-고르기-call_stt_silence_secs)로 고른다.

기존 Spring Boot DB는 `mom-is-here-server_db-data` 볼륨에 있다. 이미지 교체 전 `pg_dump -Fc` 백업을 만들고 `pg_restore -l`로 검증한다. 데이터 볼륨을 삭제하거나 재생성하지 않는다. AI 전용 DB와 확장 생성 후 공통 지식만 `python -m scripts.ingest_knowledge`로 색인한다. 가족 지식은 서버의 재색인 절차를 별도 확인한다.

문제가 생기면 Spring Boot의 `AI_BASE_URL`과 `AI_SERVICE_TOKEN`을 이전 설정으로 되돌리고 이전 app 이미지를 재기동한다. DB 이미지 교체가 있었다면 이전 이미지로 되돌리되 동일한 볼륨을 유지한다. 백업 복원은 데이터 덮어쓰기가 필요하므로 DB 무결성 문제가 확인된 경우에만 시행한다.
