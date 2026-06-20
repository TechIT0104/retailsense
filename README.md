# RetailSense

Privacy-compliant, computer-vision-powered retail analytics + CRM for Indian
small/mid-size stores. No face recognition — cloth-invariant person re-ID
(body shape/structure) keeps identity across visits and outfits, POS billing
links visual identity to names, an edge SLM answers the owner's questions in
Hinglish, and floor workers get real-time alerts about returning regulars.

**Research basis:** cloth-changing re-ID (CMIED-style disentanglement, 2025),
person de-reidentification (CVPR 2025 problem formulation — DPDP/GDPR right
to erasure), interaction-aware trajectory transformers (2025).

📋 **Track progress:** [PROGRESS.md](PROGRESS.md) ·
**Why things differ from the plan:** [docs/DECISIONS.md](docs/DECISIONS.md) ·
**Build narrative:** [docs/IMPLEMENTATION_LOG.md](docs/IMPLEMENTATION_LOG.md)

## Quick start (no cameras, no GPU needed)

```bash
pip install -r requirements-dev.txt numpy

# 1. Watch the whole pipeline work on a simulated store (14 days):
python -m edge.pipeline --simulate

# 2. Run the test suite (24 tests, unit + end-to-end):
pytest tests/

# 3. Boot the cloud API with demo data:
python -m api.seed --demo-days 14
uvicorn api.main:app --reload          # http://localhost:8000/docs

# 4. Owner dashboard:
cd dashboard && npm install && npm run dev    # http://localhost:3000
#    login: owner / owner123

# 5. Worker PWA:
cd worker_app && npm install && npm run dev   # http://localhost:3002
#    login: worker1 / worker123
```

Full local stack (MQTT + TimescaleDB + Redis + API + monitoring):
`docker compose up`

## Architecture

```
STORE (edge: Jetson Orin / laptop)                 CLOUD (AWS)
cameras -> YOLOv8 -> DeepSORT -> CMIED re-ID       MQTT consumer -> TimescaleDB
        -> zones -> identity graph (SQLite/WAL)    FastAPI + WebSocket alerts
        -> alert engine -> worker PWA (<3s)        React dashboard
        -> Phi-3 Mini (Ollama) NL queries          trajectory transformer
   only derived events cross this line ----------> (no video, no embeddings)
```

Raw video never leaves the store. Phone numbers stored as SHA-256 only.
Right-to-erasure: `POST /api/admin/customers/{id}/forget` (3-layer de-ID:
embedding shift + freeze, deny-list against re-enrollment, PII purge + audit).

## Repository map

| Path | What |
|---|---|
| `edge/` | detection, tracking, re-ID + gallery, zones, POS adapter, alerts, SLM, pipeline orchestrator, store simulator |
| `api/` | FastAPI backend, SQLAlchemy models, MQTT consumer, JWT auth |
| `dashboard/` | React owner dashboard (overview, heatmap, customers, SLM chat, notes) |
| `worker_app/` | React PWA — real-time alerts + 1-tap note logging (voice supported) |
| `ml/` | PRCC fine-tuning, evaluation (cloth-changing protocol), threshold calibration, trajectory transformer + layout reports |
| `infra/` | Dockerfiles, docker-compose, Terraform (AWS), Prometheus/Grafana, TimescaleDB schema |
| `tests/` | 24 unit + integration tests, incl. simulated 12-day end-to-end |

## Model weights & datasets (not in this repo)

Trained `.pt` weights (~100-350 MB each) and the re-ID datasets (MSMT17, PRCC,
Celeb-reID) are **not committed** — they exceed GitHub's 100 MB/file limit.
They are kept on Hugging Face / locally. Regenerate or fetch them via:

- Training: `python -m ml.reid.train` (see PROGRESS.md / `train_local.py`)
- Dataset upload helpers: `upload_to_huggingface.py`, `scripts/upload_msmt17_hf.py`

Drop trained weights into `weights/` (gitignored) before serving.

## What still needs user action

GPU fine-tuning on PRCC (`ml/reid/train.py`, ~4-6h on Colab), real camera
footage validation, AWS provisioning (`infra/terraform`), Ollama install for
live SLM (`ollama pull phi3:mini`). Details: PROGRESS.md.
