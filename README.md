# FastAPI LLM Inference

An LLM inference API built with FastAPI that decides **whether to answer, retrieve, or refuse** before it spends a model call: a cache and semantic-memory front, intent routing, an evidence gate with epistemic confidence, and a refusal path. The heavy model work sits behind a hardware-independent backend layer, so the routing and safety logic is testable (and CI-tested) without a GPU.

## What is in here

| Piece | Where | What it does |
| --- | --- | --- |
| Adaptive routing | `app/routing/orchestrator.py`, `app/routing/*_gate.py` | Information check → intent/domain classify → Redis cache → adapter / knowledge gate → RAG, reasoner or refusal |
| Backends | `app/reasoners/`, `app/judges/`, `app/moderation/`, `app/models/` | Interface → factory → backend (`ollama`, `deterministic`) for reasoner, judge, moderation; quantized model loader (`bitsandbytes` nf4) |
| Quantization benchmark | `scripts/benchmark_quantization.py`, `docs/quantization_benchmark.md` | fp16-vs-nf4 perplexity, latency, memory and ROUGE-L agreement on Qwen2.5-0.5B-Instruct |
| Confidence & refusal | `app/models/confidence.py`, `app/routing/knowledge_gate.py` | Perturbation-based epistemic confidence; gates answer vs. RAG fallback vs. refusal |
| RAG | `app/rag/` | Tavily / DuckDuckGo search, context packing and token budgeting, Redis response cache with an optional semantic cache (`data_collector.py`) |
| Observability | `app/metrics/prometheus.py`, `prometheus.yml`, `grafana/`, `locustfile.py` | Request/route/refusal metrics, Prometheus scrape config, Grafana provisioning, load-test script |
| LoRA fine-tuning | `training/`, `app/models/adapter_manager.py` | PEFT training scripts and adapter registry |
| Frontend | `frontend/` | optional Vite/React UI (`http://localhost:5173`) |

## Quick start

```bash
uv sync --all-extras
cp app/.env.example app/.env      # set API_KEY; it is required by /infer and /infer-adaptive

# full local stack (Docker infra + backend + frontend) — see dev.py
python dev.py

# or just the API on the host
python -m uvicorn app.main:app --port 8000
```

Run it without a GPU or any external service (deterministic backends, no keys for Tavily/Ollama, Redis/Mongo optional):

```bash
API_KEY=local-demo-key USE_DETERMINISTIC_INFERENCE=true USE_MOCK=true \
  python -m uvicorn app.main:app --port 8000
```

### Verified local run

Run on 2026-12-22 against the command above (Python 3.11.9, deterministic backends, no Redis/Mongo, no Tavily key), verbatim:

```console
$ curl -s http://127.0.0.1:8000/health
{"status":"ok","mongo":"down","redis":"down"}

$ curl -s -X POST http://127.0.0.1:8000/infer \
  -H "Content-Type: application/json" -d '{"prompt": "Explain quantum computing"}'
{"answer":"LLM says: Python is a great language for AI and web development.","confidence":1.0,"intent":"mock","source":"mock","refused":false}

$ curl -s -X POST http://127.0.0.1:8000/infer-adaptive \
  -H "Content-Type: application/json" -d '{"prompt": "Explain quantum computing"}'
{"answer":"Based on the provided context, the answer to 'Explain quantum computing...' incorporates relevant information. [Context: 9b79ef, Query: 51a180]\n\n(This answer may be incomplete. You can ask a follow-up.)","confidence":1.0,"intent":"unknown","source":"rag","refused":false,"citations":[]}
```

The first `/infer-adaptive` call after a cold start took 34.1 s (embedding/vector-store warm-up); the second returned in 1.1 s. With `USE_DETERMINISTIC_INFERENCE=true` the answers are fixed stubs — they show the routing envelope (`source`, `confidence`, `intent`, `refused`), not model quality. A live run needs a reasoner backend (e.g. Ollama) and the keys/settings in `app/.env`.

### API response contract

`/infer` and `/infer-adaptive` return the same semantic envelope:

```json
{
  "answer": "string",
  "confidence": 0.95,
  "intent": "simple_internal | complex_reasoning | external_search",
  "source": "redis | memory | rag | model | refused",
  "refused": false,
  "citations": []
}
```

- `confidence` is **epistemic** confidence (agreement across perturbed generations), not a probability the answer is correct.
- `refused: true` with `source: "refused"` means the guardrail blocked generation (low-information query, or no evidence and low confidence) instead of guessing.

## Architecture

```mermaid
flowchart TD
    C[Client] --> MW[X-Request-ID middleware]
    MW --> MOD[Moderation - factory: deterministic / profanity]
    MOD --> RL[Rate limit - Redis, fails open]
    RL --> ORC["Orchestrator.route_and_execute"]

    ORC --> INFO{Information density check}
    INFO -- low --> REF[refused]
    INFO --> CLS[Semantic classify: domain + confidence]
    CLS --> CACHE{Redis exact cache}
    CACHE -- hit --> RESP[Response envelope]
    CACHE --> ADP{LoRA adapter for domain?}
    ADP -- yes --> RESP
    ADP -- no --> GATE{Knowledge gate<br/>internal KB evidence +<br/>semantic score}
    GATE -- rag --> RAG[RAG<br/>Tavily / DuckDuckGo + context budget]
    GATE -- model --> CONF[Epistemic confidence<br/>perturbation agreement]
    GATE -- refuse --> REF
    CONF -- low --> REF
    CONF -- ok --> RSN[Reasoner<br/>factory: ollama / deterministic]
    RSN --> RESP
    RAG --> RESP
    REF --> RESP

    RESP --> LOG[log_interaction - feedback dataset]
    RESP --> MET[Metrics: /metrics -> Prometheus -> Grafana]
```

Design invariants (`docs/ARCHITECTURE.md`):

- **Import-time dependency isolation** — `torch`, `transformers`, `ollama`, `better_profanity` are imported lazily inside functions, so the app imports and tests without them.
- **Interface → Factory → Backend** — `Reasoner`, `Judge`, `Moderator` are abstract contracts; factories pick `ollama` or `deterministic` backends from environment variables (`USE_DETERMINISTIC_INFERENCE=true` forces the deterministic set).
- **Deterministic CI** — routing, gates, contracts and metrics are verified without hardware; model quality and retrieval effectiveness are evaluated offline (`scripts/benchmark_quantization.py`, `scripts/calibration_report.py`) and via monitoring, not in CI.

## Quantization benchmark: measured, CPU only

`scripts/benchmark_quantization.py --real` loads Qwen2.5-0.5B-Instruct twice (fp16 base and bitsandbytes nf4, the config in `app/models/quantized.py`) and measures perplexity, generation latency, model memory footprint and ROUGE-L agreement on the 8-prompt `EVAL_SET` (48 new tokens, greedy decoding).

Last real run, 2026-12-22, on this laptop's CPU (torch 2.9.1+cpu, CUDA not used; transformers 4.57.6, bitsandbytes 0.49.1, Python 3.11.9):

| Metric | base fp16 | quantized nf4 |
| --- | ---: | ---: |
| Perplexity (eval set) | 103.81 | 110.20 (+6.15%) |
| Avg latency per prompt | 33.62 s | 367.67 s (10.93x) |
| Tokens/sec | 0.985 | 0.103 |
| Model memory footprint | 988 MB | 451 MB (-54%) |
| ROUGE-L vs reference | 0.089 | 0.086 |
| Agreement with base (ROUGE-L) | — | 0.512 (drift 75% of prompts) |

What these numbers do and do not say:

- This is a **CPU** measurement. The GPU path (`--real` on a CUDA torch build) was not measured here; nf4 on GPU is expected to be much faster than the 10.9x slowdown seen on CPU, but that is not a result in this repository.
- The +6.15% perplexity delta is **above** the `< +5%` "healthy nf4" guideline in `docs/quantization_benchmark.md`; it is reported as measured, and the 8-prompt eval set is small (the doc says so).
- Memory footprint is what `model.get_memory_footprint()` reports for the loaded model, not a VRAM probe.

Reproduce with:

```bash
python -m scripts.benchmark_quantization --real        # needs torch + transformers + the model
python -m scripts.benchmark_quantization               # CI-safe deterministic pseudo-metrics
```

## Tests

```bash
CI=true python -m pytest tests -q
# 158 passed, 2 skipped in 195.66s   (Python 3.11.9, .venv with pydantic 2.12.5)
```

27 test modules cover routing and gates, API contracts, epistemic gating, truth-first behaviour, security guards, caching, metrics, structured logging, health probes, and the quantization benchmark primitives. `CI=true` skips the two tests in `tests/test_quantized.py` that load real quantized model weights; without it those two try to download/load the model.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — invariants and the Interface → Factory → Backend pattern
- [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) — `(/infer-adaptive)` decision order and response metadata semantics
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) — setup and workflow
- [docs/quantization_benchmark.md](docs/quantization_benchmark.md) — benchmark harness and how to read it

## License

MIT
