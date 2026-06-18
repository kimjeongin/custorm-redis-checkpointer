# Custom Valkey Checkpointer Chatbot

FastAPI + LangChain + LangGraph + Ollama 로 만든 **멀티턴 챗봇**입니다.
대화 메모리는 LangGraph 체크포인터가 담당하며, **직접 구현한 Valkey 체크포인터**
(`app/valkey_checkpointer.py`) 가 `thread_id` 단위로 관리합니다.

> 핵심 동작: 클라이언트는 매 턴마다 **새 메시지 1개 + `thread_id`** 만 보냅니다.
> 이전 대화는 체크포인터가 `thread_id` 기준으로 다시 불러오므로, 서버가 상태를
> 들고 있지 않아도 멀티턴이 됩니다.

## 왜 Valkey + 커스텀 체크포인터인가

이 프로젝트의 핵심 결정입니다.

- **Redis 8 라이선스 회피** — Redis 8 은 AGPLv3 / RSALv2 / SSPLv1 의 트라이 라이선스입니다.
  AGPLv3 의 네트워크 카피레프트 조항 때문에 많은 조직 정책에서 막히고, 나머지 둘은
  서비스 제공을 제한합니다. **Valkey** 는 Redis 7.2.4 에서 포크된 Linux Foundation
  프로젝트로 **BSD-3-Clause** 순수 오픈소스라 이 문제가 없습니다. (최신 **9.1** 사용)
- **공식 `langgraph-checkpoint-redis` 는 Valkey 에서 동작하지 않음** — 이 라이브러리는
  체크포인트를 **RedisJSON** 으로 저장하고 **RediSearch** 인덱스로 조회합니다. 두 모듈은
  Redis 8 엔 내장돼 있지만 **Valkey 엔 없습니다**(valkey-search 는 벡터 검색 위주의 부분
  구현이라 대체 불가). → 그래서 `BaseCheckpointSaver` 를 상속해 **코어 명령어만** 쓰는
  체크포인터를 직접 만들었습니다.
- **덤으로 얻은 네이티브 TTL** — 코어 `EXPIRE` 로 스레드마다 슬라이딩 TTL 을 겁니다.
  유휴 스레드는 알아서 사라지므로, Postgres 처럼 크론잡으로 직접 청소할 필요가 없습니다.

> 동작(get/put/list/delete 계약)은 공식 세이버와 **동일**합니다. 저장 레이아웃과
> "모듈/인덱스가 필요 없다"는 점만 다릅니다.

## 구성

| 영역 | 사용 기술 |
|---|---|
| 백엔드 | FastAPI, Uvicorn |
| 그래프/LLM | LangGraph 1.x, LangChain 1.x, `langchain-ollama` (ChatOllama) |
| 체크포인터 | **직접 구현** `AsyncValkeySaver` (`BaseCheckpointSaver` 상속, 코어 명령어만) |
| 클라이언트 | **Valkey GLIDE** (`valkey-glide`, Rust 코어 네이티브 클라이언트, RESP3) |
| UI | Gradio 6.x (FastAPI 에 mount) |
| 모델 | Ollama `qwen3.5:2b` (호스트에서 실행) |
| 저장소 | **Valkey 9.1** (모듈 불필요) |
| 대시보드 | RedisInsight (RESP 호환이라 Valkey 도 브라우징 가능) |

```
app/
  config.py              # 환경설정 (valkey_url, 체크포인터 TTL/prefix)
  valkey_checkpointer.py # ★ 커스텀 체크포인터 (코어 명령어 + 슬라이딩 TTL)
  checkpointer.py        # 체크포인터 생성 (redis-py 연결; asetup 불필요)  ← 교체 지점
  graph.py               # 단일 노드 채팅 그래프 + ChatOllama
  chat.py                # 서비스 계층 (invoke/stream/history, <think> 제거)
  schemas.py             # 요청/응답 모델
  api.py                 # REST 엔드포인트
  ui.py                  # Gradio UI
  main.py                # FastAPI 앱 + lifespan + Gradio mount
scripts/
  smoke_checkpointer.py  # 체크포인터 동작 단독 검증 (멀티턴 + 키 + TTL)
docker-compose.yml       # Valkey 9.1 + RedisInsight
```

## 사전 준비

- [uv](https://docs.astral.sh/uv/), Docker Desktop(실행 중이어야 함), Ollama
- 모델 준비: `ollama pull qwen3.5:2b` (이미 받아져 있으면 생략)

## 실행

```bash
# 0) (선택) 환경설정 커스터마이즈
cp .env.example .env

# 1) 인프라(Valkey 9.1 + RedisInsight) 기동
docker compose up -d

# 2) 의존성 설치 (Python 3.13 venv 를 uv 가 자동 생성)
uv sync

# 3) 앱 실행 — UI/REST 모두 :8000
uv run uvicorn app.main:app --reload
```

| 주소 | 내용 |
|---|---|
| http://localhost:8000 | Gradio 채팅 UI |
| http://localhost:8000/docs | FastAPI Swagger (REST API) |
| http://localhost:5540 | RedisInsight 대시보드 |

> 앱은 호스트에서 직접 실행합니다. 그래야 Ollama(`localhost:11434`) 와
> Valkey(`localhost:6379`) 에 추가 네트워크 설정 없이 바로 붙습니다.

## 멀티턴 확인

UI 에서: 1. "내 이름은 정인이야" → 2. "내 이름 뭐라고 했지?" 로 기억 여부 확인.
상단 **Thread ID** 가 곧 메모리 키이며, **새 대화** 버튼으로 초기화됩니다.

REST 로:
```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id":"t1","message":"내 이름은 정인이야"}'
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id":"t1","message":"내 이름 뭐라고 했지?"}'

curl -s localhost:8000/threads/t1/history | jq
```

체크포인터만 단독으로 검증(멀티턴 회상 + 키 + TTL 출력):
```bash
uv run python -m scripts.smoke_checkpointer
```

## 저장 레이아웃 (RedisInsight 에서 보기)

http://localhost:5540 접속하면 **`crc-valkey` 데이터베이스가 이미 추가/연결**되어 있습니다
(`docker-compose.yml` 의 RedisInsight 환경변수로 자동 설정). Browser 탭에서:

- `checkpoint:cp:{thread}:{ns}:{id}` — 체크포인트 본문 (HASH: `cp` / `metadata` / `parent`)
- `checkpoint:writes:{thread}:{ns}:{id}` — 보류 중인 채널 쓰기 (HASH)
- `checkpoint:index:{thread}:{ns}` — 정렬/최신 조회용 인덱스 (**ZSET** — RediSearch 대체)
- `checkpoint:threads` — 전체 스레드 목록 (SET, 크로스-스레드 조회용)

각 키에는 **TTL 이 걸려 카운트다운**합니다(기본 7일, 매 쓰기마다 갱신되는 슬라이딩 방식).
`thread_id` 별로 키가 쌓이고, 턴을 거듭할수록 체크포인트가 늘어나는 것을 볼 수 있습니다.

> 공식 세이버와 달리 **인덱스 생성(`asetup()`) 단계가 없고**, RedisJSON/RediSearch
> 같은 **모듈도 필요 없습니다**. 순수 코어 명령어(HSET/ZADD/SADD/SCAN/EXPIRE)만 씁니다.

## REST API

| 메서드 | 경로 | 설명 |
|---|---|---|
| `GET` | `/health` | Valkey/Ollama 연결 및 모델 보유 여부 |
| `POST` | `/chat` | 단일 응답 (`{thread_id, message}` → `{reply}`) |
| `POST` | `/chat/stream` | SSE 토큰 스트리밍 |
| `GET` | `/threads/{id}/history` | 저장된 대화 조회 |
| `DELETE` | `/threads/{id}` | 해당 thread 체크포인트 삭제 (`adelete_thread`) |

## 참고 / 트러블슈팅

- **클라이언트: Valkey GLIDE** — `redis://` URL 대신 host/port 로 연결하므로
  `app/checkpointer.py` 가 URL 을 파싱합니다. RESP3 가 기본이고, 원자적 다중 키 쓰기는
  `Batch(is_atomic=True)` + `client.exec(...)` 로 합니다(redis-py 의 pipeline 대체).
  성능은 **서버**(독립 프로세스)가 내므로 단일 노드에선 클라이언트 선택과 거의 무관하지만,
  GLIDE 는 클러스터/리플리카 토폴로지 관리가 강점입니다.
- **버전 표기 주의** — Valkey 는 클라이언트 호환을 위해 INFO 의 `redis_version` 을
  `7.2.4` 로 보고합니다. 실제 엔진 버전은 `valkey_version`(=`9.1.0`)·`server_name:valkey`
  에 있습니다.
- **모듈 오류(`FT.CREATE`/`JSON.SET`)?** — 이 구현엔 해당 없음. 코어 명령어만 쓰므로
  RedisJSON/RediSearch 가 없어도 됩니다.
- **qwen3 `<think>` 출력** — qwen3 계열은 reasoning 을 본문에 섞을 수 있어,
  `app/chat.py` 의 `extract_answer()` 가 이를 제거합니다.
- **Docker 데몬** — `docker compose up` 전에 Docker Desktop 이 실행 중이어야 합니다.
- **TTL 조정** — `CHECKPOINT_TTL_SECONDS`(기본 604800=7일). `0` 이면 만료 없음.
