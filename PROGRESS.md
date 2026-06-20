# RetailSense — Build Progress Tracker

> **Purpose of this file:** Single place to see what is DONE, IN PROGRESS, and NOT STARTED.
> Updated by the implementing agent as work proceeds. If a session ends mid-build,
> resume from the first unchecked item. Detailed narrative is in `docs/IMPLEMENTATION_LOG.md`.
> Deviations from the original plan are justified in `docs/DECISIONS.md`.

**Source plan:** `docs/retail_analytics_system_plan.md` (the original roadmap)
**Last updated:** 2026-06-11 (session 1)

---

## Status Legend
- [x] Done — code written and smoke-tested where possible
- [~] Partial — code written, needs user action (GPU training, AWS account, hardware)
- [ ] Not started

## Phase 0 — Setup
- [x] Monorepo structure (`edge/`, `api/`, `dashboard/`, `worker_app/`, `ml/`, `infra/`, `tests/`)
- [x] Progress tracking files (this file, IMPLEMENTATION_LOG.md, DECISIONS.md)
- [x] requirements files, .gitignore, pre-commit config, docker-compose.yml
- [ ] `git init` + first commit — **USER ACTION** (run `git init && git add -A && git commit -m "initial scaffold"`)

## Phase 1 — Detection + Tracking
- [x] YOLOv8 detection wrapper (`edge/detection/`)
- [x] DeepSORT single-camera tracking (`edge/tracking/`)
- [~] Test on real footage — **USER ACTION**: needs webcam/sample video; simulation mode provided instead

## Phase 2 — Cloth-Changing Re-ID
- [x] CMIED-style disentangled re-ID model architecture (`edge/reid/model.py`)
- [x] Embedding gallery with cross-camera matching (`edge/reid/gallery.py`)
- [x] De-identification module (`edge/reid/deidentify.py`) — improved vs plan, see DECISIONS.md #3
- [x] Training script for PRCC fine-tuning (`ml/reid/train.py`)
- [~] Actual fine-tuning on PRCC — **USER ACTION**: needs GPU + PRCC dataset download (request form)
- [~] Rank-1 benchmark — runs via `ml/reid/evaluate.py` once trained

## Phase 3 — Zones + Data Pipeline
- [x] Zone polygon assignment (`edge/zones/`)
- [x] Zone config tool (JSON-based; interactive drawing tool in `edge/zones/zone_config_tool.py`)
- [x] Edge→cloud event publisher (MQTT default, Kafka optional — see DECISIONS.md #1)
- [x] TimescaleDB schema (`infra/sql/schema.sql`)

## Phase 4 — Identity Graph + POS
- [x] POS adapter base + CSV watcher + Vyapar stub (`edge/pos_adapter/`)
- [x] Billing-time identity linking with ambiguity handling (improved vs plan, see DECISIONS.md #4)
- [x] Regular-customer detection logic

## Phase 5 — CRM + Alerts
- [x] Alert trigger engine (`edge/alerts/`)
- [x] WebSocket alert delivery (in API: `/ws/alerts/{worker_id}`)
- [x] Worker PWA (`worker_app/`)
- [~] <3s end-to-end latency test — **USER ACTION**: needs real camera setup

## Phase 6 — SLM
- [x] Ollama client + prompts + query pipeline (`edge/slm/`)
- [x] Graceful fallback when Ollama not installed (rule-based answers)
- [~] Live Phi-3 Mini testing — **USER ACTION**: `ollama pull phi3:mini` then run

## Phase 7 — Dashboard + Analytics
- [x] Analytics endpoints (summary, zones, heatmap, conversion)
- [x] Heatmap engine with EMA decay (`edge/analytics/heatmap.py`)
- [x] React owner dashboard (`dashboard/`)

## Phase 8 — Trajectory Prediction
- [x] Trajectory transformer model + training script (`ml/trajectory/`)
- [x] Synthetic trajectory data generator (lets you train/test before real data exists)
- [~] Training on real store data — needs 2+ weeks of live operation

## Phase 9 — Privacy / De-ReID
- [x] De-ID admin API endpoint + audit logging
- [x] DPDP compliance documentation (`docs/DPDP_COMPLIANCE.md`)

## Phase 10 — DevOps
- [x] Dockerfiles (edge + API), docker-compose for local dev
- [x] GitHub Actions CI (`.github/workflows/ci.yml`)
- [x] Terraform skeleton (`infra/terraform/`) — **USER ACTION**: needs AWS account, `terraform apply`
- [x] Prometheus + Grafana configs
- [x] Unit tests (`tests/`)

---

## Immediate next steps for the user (in order)
1. `cd retailsense && git init && git commit` — get this under version control NOW.
2. `pip install -r requirements-edge.txt` (or use docker-compose) and run `python -m edge.pipeline --simulate` to see the full pipeline work end-to-end with synthetic people.
3. Run `pytest tests/` — all core logic is covered.
4. Request PRCC dataset access (takes days — do it early): see `ml/datasets/README.md`.
5. Get GPU time (Colab/Kaggle free tier works) and run `ml/reid/train.py`.
6. Record 30 min of test footage and run pipeline with `--video path/to/file.mp4`.
