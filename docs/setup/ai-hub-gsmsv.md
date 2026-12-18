# GSMSV AI Hub 배포 체크포인트

운영 키는 채팅이나 Git에 넣지 않는다. 운영자가 `ssh -t cklob`로 접속한 터미널에서 다음을 실행한다.

```sh
cd ~/mom-is-here-server
umask 077
read -rsp 'AI Hub key: ' AI_HUB_API_KEY; echo
printf 'AI_HUB_API_KEY=%s\n' "$AI_HUB_API_KEY" > .ai-hub.env
unset AI_HUB_API_KEY
```

키가 설정된 뒤 `LLM_PROVIDER=ai_hub`, `EMBEDDING_PROVIDER=ai_hub`, `MAIN_MODEL=flash-next`, `LIGHT_MODEL=flash-next`, `EMBEDDING_MODEL=embeddinggemma-2`, `EMBEDDING_DIMENSIONS=768`을 설정한다. `AI_BASE_URL`은 `http://ai:8000`을 유지한다. 키 만료 전에 갱신한다.

기존 Spring Boot DB는 `mom-is-here-server_db-data` 볼륨에 있다. 이미지 교체 전 `pg_dump -Fc` 백업을 만들고 `pg_restore -l`로 검증한다. 데이터 볼륨을 삭제하거나 재생성하지 않는다. AI 전용 DB와 확장 생성 후 공통 지식만 `python -m scripts.ingest_knowledge`로 색인한다. 가족 지식은 서버의 재색인 절차를 별도 확인한다.

문제가 생기면 Spring Boot의 `AI_BASE_URL`과 `AI_SERVICE_TOKEN`을 이전 설정으로 되돌리고 이전 app 이미지를 재기동한다. DB 이미지 교체가 있었다면 이전 이미지로 되돌리되 동일한 볼륨을 유지한다. 백업 복원은 데이터 덮어쓰기가 필요하므로 DB 무결성 문제가 확인된 경우에만 시행한다.
