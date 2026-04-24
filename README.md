# Holocron — WhatsApp ↔ LangGraph Agent

A production-grade, extensible LangGraph agent that replies to WhatsApp messages
via a local `whatsapp-web.js` bridge and uses **OpenRouter** as the LLM gateway.

Starts as a single-node graph (LLM only). Extend to tool-use, multi-agent, or
RAG by editing a handful of files — no rewrite required.

## Architecture

```
WhatsApp mobile
      │  (end-to-end encrypted)
      ▼
WhatsApp Web  ──Puppeteer──▶  bridge/whatsapp_bridge.js  (Node, port 3000)
                                      │ HTTP POST /chat
                                      ▼
                       agent/app.py  (FastAPI, port 8000)
                                      │
                                      ▼
                       agent/graph.py (LangGraph StateGraph)
                                      │
                                      ▼
                       agent/nodes/chat.py  ──▶  OpenRouter  (any model)
                                      ▲
                                      │
                       Checkpointer  (InMemorySaver | SQLite)
                              keyed on WhatsApp chat id = thread_id
```

Everything runs **locally** — no public URL required. Session auth is cached in
`bridge/.wwebjs_auth/` so you scan the QR only once.

## Quick start

### 1. Prerequisites

- Python 3.10+
- Node.js 18+
- A WhatsApp account on your phone
- An [OpenRouter](https://openrouter.ai/) API key

### 2. Install

```bash
python -m venv .venv && source .venv/bin/activate
make install             # pip install -r requirements.txt
make install-bridge      # (cd bridge && npm install)
```

### 3. Configure

```bash
cp .env.example .env
# then edit .env and set OPENROUTER_API_KEY (at minimum)
```

Minimum required variable: `OPENROUTER_API_KEY`. Default model is
`google/gemini-3-flash-preview`; override with any
[OpenRouter model id](https://openrouter.ai/models).

### 4. Run (two terminals)

```bash
# terminal 1
make run-agent
# → uvicorn agent.app:app on http://0.0.0.0:8000

# terminal 2
make run-bridge
# → scan the QR in WhatsApp: Settings → Linked Devices → Link a Device
```

Send a WhatsApp message to your own number (or have a friend message you). The
bridge forwards it to `/chat`, the graph replies, and the bridge posts the reply
back into the chat.

### 5. Smoke test without WhatsApp

```bash
curl -s http://localhost:8000/health | jq
curl -s -X POST http://localhost:8000/chat \
  -H 'content-type: application/json' \
  -d '{"session_id":"demo","message":"hello","sender_name":"me"}' | jq
```

## Project layout

```
holocron/
├── agent/                 # Python package — the LangGraph service
│   ├── app.py             # FastAPI app: /chat and /health
│   ├── config.py          # pydantic-settings, reads .env
│   ├── graph.py           # StateGraph builder + langgraph.json entrypoint
│   ├── llm.py             # OpenRouter chat model factory
│   ├── logging_conf.py    # structlog JSON logging
│   ├── state.py           # TypedDict AgentState
│   ├── nodes/chat.py      # single LLM node (system prompt + invoke)
│   └── tools/             # extension point — currently empty
├── bridge/                # Node.js whatsapp-web.js bridge
│   ├── whatsapp_bridge.js
│   └── package.json
├── tests/                 # pytest suite, LLM stubbed
├── langgraph.json         # for `langgraph dev` / LangSmith Deployment
├── Makefile               # common commands
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## Latency & tuning

**Hard reality check.** A *full* LLM-generated reply cannot complete in single-digit milliseconds — the model compute alone costs ≥150 ms. Realistic bottoms:

| Metric | Achievable |
|---|---|
| Perceived response (typing indicator visible) | **~50 ms** |
| Time to first token | **~200–400 ms** |
| Full reply delivered to WhatsApp | **~400–800 ms** |
| End-to-end non-LLM work (bridge + FastAPI + graph) | **<10 ms** |

Optimisations already wired into this repo:

- **HTTP keep-alive** everywhere — `httpx` pool in `agent/llm.py`, `http.Agent({keepAlive:true})` in `bridge/whatsapp_bridge.js`.
- **Typing indicator** fired in parallel with the agent call (`chat.sendStateTyping()`), so the user sees activity in ~50 ms.
- **Startup warm-up** (`WARMUP_ON_STARTUP=true`) opens the TLS connection to OpenRouter before the first real message, saving ~100–200 ms.
- **History trim** (`HISTORY_MAX_MESSAGES=12`) — only the most recent N messages go to the LLM, so prompt size does not grow unbounded.
- **Tight output cap** (`LLM_MAX_TOKENS=256`) — replies are 1–3 sentences, so we do not wait for tokens we will not use.
- **Async all the way** — `ainvoke` in the node, async FastAPI handler, shared async `httpx` client.
- **One retry** on failure (`max_retries=1`) — snappier surfacing of errors; the bridge replies with a friendly fallback.

Further levers you can pull via `.env`:

- **Pick a faster model.** For Llama family, point OpenRouter at Groq / Cerebras:
  ```
  OPENROUTER_MODEL=meta-llama/llama-3.1-8b-instruct
  OPENROUTER_PROVIDERS=Groq,Cerebras,Together
  ```
  Groq routinely delivers 400+ tokens/second ⇒ a 40-token reply completes in ~100 ms after TTFT.
- **Shorter cap** — drop `LLM_MAX_TOKENS` to 128 for tweet-sized replies.
- **Smaller window** — `HISTORY_MAX_MESSAGES=6` if long-term context is unnecessary.
- **Colocate** the agent + bridge on the same box (default) so the localhost hop stays <1 ms.

Logs include `latency_ms` per `/chat` request and an `llm_warmup_ok` event with `warmup_ms` at startup so you can see exactly where the time goes.

## Configuration reference

All settings live in `.env` — see `.env.example` for the full list.

| Key                    | Default                                | Purpose |
| ---------------------- | -------------------------------------- | ------- |
| `OPENROUTER_API_KEY`   | —                                      | **Required.** OpenRouter API key. |
| `OPENROUTER_MODEL`     | `google/gemini-3-flash-preview`        | Any OpenRouter model id. |
| `OPENROUTER_APP_NAME`  | `holocron-whatsapp-agent`              | Shown in OpenRouter dashboard. |
| `OPENROUTER_APP_URL`   | repo URL                               | Sent as `HTTP-Referer`. |
| `OPENROUTER_PROVIDERS` | (auto)                                 | Comma-separated provider slugs to pin (e.g. `Groq,Cerebras`). |
| `OPENROUTER_ALLOW_FALLBACKS` | `true`                           | Allow OpenRouter to fall back if pinned providers are degraded. |
| `LLM_TEMPERATURE`      | `0.7`                                  | Sampling temperature. |
| `LLM_MAX_TOKENS`       | `256`                                  | Max reply length (keep low for latency). |
| `LLM_TIMEOUT_SECONDS`  | `30`                                   | Per-request LLM HTTP timeout. |
| `HISTORY_MAX_MESSAGES` | `12`                                   | How many recent messages to send to the LLM. |
| `WARMUP_ON_STARTUP`    | `true`                                 | Pre-open the TLS connection to OpenRouter. |
| `AGENT_HOST` / `AGENT_PORT` | `0.0.0.0` / `8000`                | FastAPI bind address. |
| `LOG_LEVEL`            | `INFO`                                 | structlog level. |
| `CHECKPOINTER`         | `memory`                               | `memory` or `sqlite`. |
| `SQLITE_PATH`          | `./data/checkpoints.sqlite`            | Path for sqlite checkpointer. |
| `PYTHON_AGENT_URL`     | `http://localhost:8000/chat`           | Where the Node bridge POSTs. |
| `BRIDGE_PORT`          | `3000`                                 | Node bridge HTTP port. |

## Persistence

Conversation memory is checkpointed per `thread_id`, where `thread_id` equals
the WhatsApp chat id (e.g. `94771234567@c.us`). Two backends are supported:

- **`CHECKPOINTER=memory`** (default) — `InMemorySaver`; history is lost on
  restart. Fine for dev.
- **`CHECKPOINTER=sqlite`** — `langgraph-checkpoint-sqlite` saves to
  `SQLITE_PATH`. Install the extra with `pip install -r requirements.txt`
  (already listed) and set the env var. Schema is auto-created.

Upgrading to Postgres/Redis later is a one-file change in
`agent/graph.py::_build_checkpointer`.

## Running under the LangGraph dev server

`langgraph.json` points to `./agent/graph.py:graph`. If you install the
LangGraph CLI (`pip install langgraph-cli`), you can run:

```bash
make langgraph-dev
```

This gives you LangGraph Studio, background runs, thread management, and
streaming out of the box — without any code change to this repo.

## Extending the agent

### Add a tool

1. Create the tool in `agent/tools/`, e.g. `agent/tools/search.py`:

   ```python
   from langchain_core.tools import tool

   @tool
   def web_search(query: str) -> str:
       """Search the web and return the top snippets."""
       ...
   ```

2. Register it in `agent/tools/__init__.py`:

   ```python
   from agent.tools.search import web_search
   TOOLS = [web_search]
   ```

3. Bind tools to the model in `agent/llm.py`:

   ```python
   from agent.tools import TOOLS
   model = ChatOpenAI(...).bind_tools(TOOLS)
   ```

4. Add a `ToolNode` and a conditional edge in `agent/graph.py`:

   ```python
   from langgraph.prebuilt import ToolNode, tools_condition

   builder.add_node("tools", ToolNode(TOOLS))
   builder.add_conditional_edges("chat", tools_condition)
   builder.add_edge("tools", "chat")
   ```

### Add another node / agent

Drop a new module in `agent/nodes/`, register it in `agent/nodes/__init__.py`,
and wire edges in `agent/graph.py::build_graph`. State schema lives in one
place (`agent/state.py`) — extend it with new channels as needed.

### Change the personality

Edit `SYSTEM_PROMPT` in `agent/nodes/chat.py`.

### Switch models

Change `OPENROUTER_MODEL` in `.env`. No code change.

## Tests

```bash
make test
```

Tests stub out the LLM via `FakeMessagesListChatModel` so they run offline.

## Operational notes

- **Group chats & status updates** are filtered out in the bridge
  (`msg.isGroupMsg`, `status@broadcast`). Remove those guards if you want them.
- **Media messages** (images, docs, audio) are currently ignored — extend the
  bridge with `msg.hasMedia` + `msg.downloadMedia()`, then add a multimodal
  content block to the `HumanMessage` in `agent/app.py`.
- **Graceful fallback**: the agent returns HTTP 200 with a friendly reply on
  any unhandled exception, so the bridge always gets something to send back.
- **Observability**: structured JSON logs include `request_id`, `session_id`,
  `latency_ms`, `reply_len`. Enable LangSmith tracing by setting
  `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY` in `.env` — no code change.

## Security

- Never commit `.env` or `bridge/.wwebjs_auth/` — both are in `.gitignore`.
- `bridge/.wwebjs_auth/` contains your logged-in WhatsApp session; treat it
  like a password.
- Consider firewalling port `8000` — the agent assumes trusted callers.

## License

MIT
