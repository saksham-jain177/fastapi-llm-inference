# FastAPI LLM Inference

An inference service that decides **whether** a language model should answer, and **from what evidence** — and keeps that decision measurable.

Three things it actually does:

- **Evidence-gated adaptive routing.** Every `/infer-adaptive` request runs a fixed pipeline that may refuse, serve a cache, retrieve, or answer — decided per request, not per deployment.
- **4-bit local inference.** `bitsandbytes` nf4 quantization measured against its fp16 baseline on real hardware, with the numbers and the caveats both in this file.
- **Hardware-independent evaluation.** A 165-test suite whose default run needs no GPU, no Docker, no network and no model weights, and finishes in under 30 s.

## What it does

### The adaptive routing pipeline

`POST /infer-adaptive` is not a prompt passthrough. Each request runs this order:

| # | Stage | What it decides |
|---|-------|-----------------|
| 1 | Information density — `app/routing/information_gate.py` | Is there enough signal to be worth any compute? Low-information queries are refused before a model is called. |
| 2 | Semantic classification — `app/routing/semantic_router.py` | Which domain (code / medical / legal / general)? Below the 0.35 confidence threshold the query becomes `unknown` instead of a guess. |
| 3 | Hot cache — `app/rag/data_collector.py` | Embedding-similarity cache in Redis. A hit short-circuits the rest of the pipeline. |
| 4 | Knowledge gate — `app/routing/knowledge_gate.py` | `rag` / `model` / `refuse`, decided from semantic score, evidence availability and epistemic confidence — evidence first, confidence second. |
| 5 | Execution | RAG over live web results with citations, a LoRA adapter, or the base model. |
| 6 | Response | The standardised semantic envelope below. |

The gate is the point of the design: the model is treated as a language synthesiser, not a knowledge oracle, so it only speaks directly when the answer is grounded.

Observed against a clean install with deterministic routing — real HTTP, real retrieval:

| Request | `intent` | `source` | `refused` |
|---|---|---|---|
| `"hi"` | `unknown` | `refused` | **true** |
| `"Explain quantum computing"` | `unknown` | `rag` (4 citations) | false |
| `"Write a python function to sort a list"` | `code` | `rag` (3 citations) | false |

### 4-bit quantization

`app/models/quantized.py` builds a `BitsAndBytesConfig` for nf4 with double quantization, used for local generation. The measured trade-off on a consumer laptop GPU is in [Measured: quantization cost](#measured-quantization-cost) — it is not a free win, and this README does not pretend otherwise.

### Hardware-independent evaluation

The system follows an **Interface → Factory → Backend** pattern (`Reasoner`, `Judge`, `Moderator`). No heavy or hardware-specific library is imported at module scope — `torch`, `transformers`, `sentence-transformers` and friends are imported inside the branch that needs them. Consequence: the app imports, the API serves, and the routing logic is fully testable on a machine with no GPU, no model weights and no daemons. Switching `USE_DETERMINISTIC_INFERENCE=true` forces the deterministic backends.

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for the invariants.

### Observability

- Prometheus at `/metrics`: request latency, plus `orchestrator_route_latency_seconds{route}` and `orchestrator_route_total{route}`, instrumented inside the orchestrator so every entry point is covered and the measured window is the pipeline rather than the HTTP layer.
- Structured logs with `X-Request-ID` propagation into every log record.
- `prometheus.yml` and a provisioned Grafana dashboard under `grafana/`.

## Quickstart

### Minimal — no GPU, no Docker, no model weights, no API keys

Verified end to end on a clean virtualenv. Eight direct dependencies, and the full adaptive pipeline serves with deterministic routing:

```bash
git clone https://github.com/saksham-jain177/fastapi-llm-inference.git
cd fastapi-llm-inference

uv venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
uv pip install fastapi uvicorn pydantic python-dotenv \
                sse-starlette prometheus-client numpy tavily-python

cp app/.env.example app/.env             # optional; TAVILY_API_KEY adds citations

USE_DETERMINISTIC_INFERENCE=true uvicorn app.main:app --port 8000
```

Then, in a second shell:

```bash
curl -X POST http://localhost:8000/infer-adaptive \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain quantum computing"}'

curl -X POST http://localhost:8000/infer-adaptive \
  -H "Content-Type: application/json" \
  -d '{"prompt": "hi"}'                    # refused=true, no model call
```

Notes from actually running this:

- `numpy` and `tavily-python` are in the list because the routing path imports them; without them `/infer-adaptive` fails at request time, not at startup.
- **No API key is required.** Without `TAVILY_API_KEY`, the retrieval leg still answers — it just returns zero citations. The refusal and gate paths behave identically.
- Redis and Mongo are optional. `/health` reports them as `"down"` and the service still serves; the hot-cache and semantic-memory layers are simply inactive.
- `/model-info` needs `torch` and reports `{"mode": "error", ...}` without it. Everything else works.

### Full stack — real inference

`uv sync --all-extras` installs the complete dependency set (torch, transformers, chromadb, sentence-transformers, motor). `dev.py` then brings up Docker infrastructure, uvicorn and the Vite frontend together:

```bash
uv sync --all-extras
cp app/.env.example app/.env
python dev.py
```

Setup details and the training pipelines are in [DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Measured: quantization cost

Qwen2.5-0.5B-Instruct, fp16 vs nf4, 8 fixed prompts × 48 new tokens, greedy decoding, produced by the repo's own harness (`scripts/benchmark_quantization.py`):

```bash
python -m scripts.benchmark_quantization --real     # requires CUDA torch + model weights
```

Two environment requirements, both learned the hard way: `--real` needs a **CUDA build** of torch (the locked default on Windows is CPU-only), and **transformers 4.57.x** — transformers 5.x aborts at model load trying to kernelize through `triton`. The CI-safe deterministic mode (`python -m scripts.benchmark_quantization`, no GPU, pseudo-metrics) runs on the plain locked environment.

| Metric | base fp16 | nf4 | Δ |
|---|---|---|---|
| Avg generation latency | 2.04 s | 2.60 s | **+27% slower** |
| Tokens/sec | 16.2 | 14.6 | −10% |
| Perplexity | 104.13 | 110.00 | +5.64% |
| ROUGE-L vs reference | 0.089 | 0.087 | −0.002 |
| Model memory | 988 MB | 451 MB | **−54%** |
| Output agreement with fp16 (ROUGE-L) | — | 0.511 | — |

Hardware and stack: RTX 4050 Laptop GPU (6 GB), torch 2.11.0+cu128, transformers 4.57.6, Python 3.12.

A second independent run is why the latency numbers carry a tolerance:

| | run 1 | run 2 |
|---|---|---|
| fp16 latency | 2.04 s | 1.73 s |
| nf4 latency | 2.60 s | 2.29 s |
| nf4 / fp16 ratio | 1.27× | 1.32× |

Quality metrics reproduced **bit-identically** across both runs (greedy decoding); latency moved 12–15% run to run. So read the quality delta as exact and the latency delta as ±15%.

Read this honestly: on a 6 GB card with a 0.5B model there is no memory pressure, so nf4 buys 54% less memory for 27% more latency and slightly worse outputs. It earns its place when the model does not otherwise fit — not here. The harness, the interpretation ranges and how to extend the eval set are documented in [quantization_benchmark.md](docs/quantization_benchmark.md).

## API contract

Both `/infer` and `/infer-adaptive` return a standardised semantic envelope:

```json
{
  "answer": "string",
  "confidence": 0.95,
  "intent": "code | medical | legal | general | unknown",
  "source": "rag | model | redis | refused",
  "refused": false,
  "citations": [{ "title": "…", "url": "…", "content": "…", "score": 0.86 }]
}
```

`/infer` (non-adaptive) returns the same envelope; it reports `source: model` and the intent `simple_internal`, or `mock` when `USE_MOCK=true`.

- **Confidence** is epistemic — agreement across sampled generations — not the probability the answer is correct.
- **Refusal** (`refused=true`) means the gate blocked generation to avoid an ungrounded answer.

Other endpoints: `/infer-stream` and `/infer-adaptive/stream` (SSE), `/infer-rag`, `/infer-lora`, `/metrics`, `/health`, `/health/live`, `/health/ready`, `/model-info`, `/system-stats`, `/feedback`.

## Testing

```bash
pytest                    # offline subset — no downloads, no daemons
pytest -m model           # loads pretrained weights (all-MiniLM, Laya)
pytest -m integration     # needs a live service
pytest -m ""              # everything
```

Current state on this branch — **165 collected; 157 pass, 8 deselected** (`pytest -q`, offline), wall time ~22 s and observed at 21.5–25.1 s across runs. The 8 deselected are the tests that load pretrained weights or need a GPU; they are excluded by marker via `addopts`, not deleted. CI additionally enforces a coverage floor.

## Limitations

Stated plainly, because they bound what the repo proves:

- **Deterministic mode is a logic harness, not a model.** `USE_DETERMINISTIC_INFERENCE=true` answers from keywords and templates. It proves the pipeline, routing and contracts — it says nothing about answer quality. Do not quote its output as model behaviour.
- **The benchmark is one model, one GPU, one small eval set.** 0.5B parameters, a laptop 4050, 8 prompts, greedy decoding. It is a directional signal, not a quality verdict, and it does not generalise to larger models or datacenter GPUs.
- **Perplexity is prompt-token loss, not answer quality.** The harness computes teacher-forced loss over the chat-templated *prompt*, so the absolute value (104) is meaningless on its own — only the fp16-vs-nf4 delta is.
- **Epistemic confidence is not calibrated.** It is sample agreement. `0.95` does not mean 95% likely correct.
- **Retrieval quality depends on Tavily.** Without a key you get an answer with no citations; with a key you inherit whatever the search results say. There is no offline corpus fallback on this path.
- **`API_KEY` is a misconfiguration guard, not authentication.** The endpoints check that the variable is set; they do not verify its value. This is a development service, not a hardened public deployment — rate limiting is Redis-backed and deliberately fails open.
- **The semantic cache and memory layers need Redis/Mongo.** Without them the service runs correctly, just without caching or semantic memory; those paths are not exercised by the minimal quickstart.
- **`docs/WALKTHROUGH.md` describes an earlier revision.** It references `QueryAnalyzer` and `FeedbackRetriever`, which no longer exist in `app/`. `ARCHITECTURE.md` and the source are current.

## Documentation

| Doc | Contents |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Core invariants: dependency isolation, Interface → Factory → Backend, deterministic CI |
| [DEVELOPMENT.md](docs/DEVELOPMENT.md) | Setup, workflow, test markers, training pipelines |
| [quantization_benchmark.md](docs/quantization_benchmark.md) | Benchmark harness, metrics, healthy ranges |
| [internal_kb.md](docs/internal_kb.md) | Internal knowledge-base retrieval |
| [WALKTHROUGH.md](docs/WALKTHROUGH.md) | Historical pipeline walkthrough (see Limitations) |

## License

MIT
