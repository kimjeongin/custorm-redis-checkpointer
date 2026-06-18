# Custom Redis Checkpointer Chatbot

FastAPI + LangChain + LangGraph + Ollama 로 만든 **멀티턴 챗봇**입니다.
대화 메모리는 LangGraph 의 체크포인터가 담당하며, 1단계인 지금은 공식
`langgraph-checkpoint-redis` 의 **`AsyncRedisSaver`** 를 사용합니다.
(다음 단계에서 이 부분을 직접 만든 *custom* 체크포인터로 교체하는 것이 목표입니다.)

> 핵심 동작: 클라이언트는 매 턴마다 **새 메시지 1개 + `thread_id`** 만 보냅니다.
> 이전 대화는 Redis 체크포인터가 `thread_id` 기준으로 다시 불러오므로, 서버가
> 상태를 들고 있지 않아도 멀티턴이 됩니다.

## 구성

| 영역 | 사용 기술 |
|---|---|
| 백엔드 | FastAPI 0.137+, Uvicorn |
| 그래프/LLM | LangGraph 1.x, LangChain 1.x, `langchain-ollama` (ChatOllama) |
| 체크포인터 | `langgraph-checkpoint-redis` 0.4+ (`AsyncRedisSaver`) |
| UI | Gradio 6.x (FastAPI 에 mount) |
| 모델 | Ollama `qwen3.5:2b` (호스트에서 실행) |
| 저장소 | **Redis 8** (쿼리 엔진 + JSON 모듈 내장) |
| 대시보드 | **RedisInsight** |

```
app/
  config.py        # 환경설정 (pydantic-settings)
  checkpointer.py  # AsyncRedisSaver 생성/초기화  ← 추후 custom 으로 교체할 지점
  graph.py         # 단일 노드 채팅 그래프 + ChatOllama
  chat.py          # 서비스 계층 (invoke/stream/history, <think> 제거)
  schemas.py       # 요청/응답 모델
  api.py           # REST 엔드포인트
  ui.py            # Gradio UI
  main.py          # FastAPI 앱 + lifespan + Gradio mount
scripts/
  smoke_checkpointer.py  # 체크포인터 동작만 단독 검증
docker-compose.yml # Redis 8 + RedisInsight
```

## 사전 준비

- [uv](https://docs.astral.sh/uv/), Docker Desktop(실행 중이어야 함), Ollama
- 모델 준비: `ollama pull qwen3.5:2b` (이미 받아져 있으면 생략)

## 실행

```bash
# 0) (선택) 환경설정 커스터마이즈
cp .env.example .env

# 1) 인프라(Redis 8 + RedisInsight) 기동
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
> Redis(`localhost:6379`) 에 추가 네트워크 설정 없이 바로 붙습니다.

## 멀티턴 확인

UI 에서:
1. "내 이름은 정인이야" → 2. "내 이름 뭐라고 했지?" 로 기억 여부 확인.
   상단 **Thread ID** 가 곧 Redis 메모리 키이며, **새 대화** 버튼으로 초기화됩니다.

REST 로:
```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id":"t1","message":"내 이름은 정인이야"}'
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id":"t1","message":"내 이름 뭐라고 했지?"}'

# 저장된 대화 그대로 확인
curl -s localhost:8000/threads/t1/history | jq
```

체크포인터만 단독으로 검증:
```bash
uv run python -m scripts.smoke_checkpointer
```

## RedisInsight 에서 체크포인트 보기

http://localhost:5540 접속하면 **`crc-redis` 데이터베이스가 이미 추가/연결**되어 있습니다.
약관 동의나 수동 추가가 필요 없습니다 — `docker-compose.yml` 의 RedisInsight
환경변수로 자동 설정됩니다:

```yaml
RI_ACCEPT_TERMS_AND_CONDITIONS: "true"  # EULA 자동 동의
RI_REDIS_HOST: redis                    # compose 서비스 이름
RI_REDIS_PORT: "6379"
RI_REDIS_ALIAS: crc-redis               # 목록에 보일 이름
```

`crc-redis` 클릭 → **Browser** 탭에서 키를 확인합니다.

- `checkpoint:*` — 체크포인트 본문
- `checkpoint_write:*` — 채널 쓰기 기록
- `checkpoint_blob:*` — 큰 값(blob)
- `checkpoint_latest:*` — 스레드별 최신 체크포인트 포인터
- Search 탭에서 체크포인터가 만든 인덱스(`FT.INFO`)도 확인 가능합니다.

`thread_id` 별로 키가 쌓이고, 턴을 거듭할수록 체크포인트가 늘어나는 것을 볼 수 있습니다.

> 참고: env 로 주입한 연결은 RedisInsight 재시작 때마다 다시 적용됩니다. 환경변수를
> 지우고 재시작하면 사전 등록된 연결도 사라집니다(수동 추가 분은 영향 없음).

## REST API

| 메서드 | 경로 | 설명 |
|---|---|---|
| `GET` | `/health` | Redis/Ollama 연결 및 모델 보유 여부 |
| `POST` | `/chat` | 단일 응답 (`{thread_id, message}` → `{reply}`) |
| `POST` | `/chat/stream` | SSE 토큰 스트리밍 |
| `GET` | `/threads/{id}/history` | 저장된 대화 조회 |
| `DELETE` | `/threads/{id}` | 해당 thread 체크포인트 삭제 |

## 참고 / 트러블슈팅

- **qwen3 `<think>` 출력**: qwen3 계열은 reasoning(`<think>...</think>`)을 본문에
  섞어 내보낼 수 있어, `app/chat.py` 의 `extract_answer()` 가 이를 제거합니다.
- **Redis 모듈**: `AsyncRedisSaver` 는 RediSearch/RedisJSON 명령을 사용합니다.
  Redis 8 공식 이미지는 이를 내장합니다. 만약 `FT.CREATE`/`JSON.SET` 관련
  오류가 나면 `docker-compose.yml` 의 이미지를 `redis/redis-stack-server:latest`
  로 바꾸면 됩니다.
- **`redis` 클라이언트 버전**: Python `redis` 라이브러리는 `redisvl` 제약으로 `<8.0`
  으로 고정됩니다. 이는 **서버**인 Redis 8 과 무관하며, 6.x/7.x 클라이언트가 Redis 8
  서버에 정상 연결됩니다.
- **Docker 데몬**: `docker compose up` 전에 Docker Desktop 이 실행 중이어야 합니다.
