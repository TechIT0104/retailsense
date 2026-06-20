# Implementation Log

Chronological narrative of what was built, by whom, and in what state.
Newest entries at the bottom. Each entry: date, what was done, known gaps.

---

## 2026-06-11 — Session 1 (Claude agent build)

**Goal:** Full repo scaffold per `PROGRESS.md`, all modules as runnable code,
simulation mode standing in for cameras/Jetson/AWS.

### Done this session
- Repo structure, requirements, docker-compose, CI, progress docs
- (entries appended below as modules complete)

### Log entries

**[1] Scaffold + tracking docs** — Created monorepo layout, PROGRESS.md,
DECISIONS.md (9 documented deviations/improvements), this log.

**[2] Edge ML core** — `edge/detection`, `edge/tracking`, `edge/reid/`
(DisentangledReID model with gradient-reversal clothing branch, exemplar-set
gallery with probe(), 3-layer de-ID). All have graceful fallbacks when heavy
deps are absent.

**[3] Edge business logic + pipeline** — zones (pure-python point-in-polygon
+ cv2 drawing tool), MQTT/Kafka/Noop transport with disk spool, SQLite/WAL
identity store, CSV-watcher POS adapter, probabilistic identity linker, alert
engine (return/browse/churn), heatmap + zone stats, `edge/pipeline.py`
orchestrator with `--simulate` mode.

**[4] VERIFIED end-to-end** — ran `python -m edge.pipeline --simulate --days 14`:
30 unique identities maintained across days despite per-day clothing changes,
9 regulars detected, 3 POS name links established, 4 alerts fired including
churn detection of a deliberately vanished regular. **Found and fixed a bug in
the original plan:** §4.3's "prune gallery after 24h" would delete every
customer's visual identity overnight, making regular/churn detection
impossible. Changed default to 30 days (DECISIONS #10 — added).

**Note for future sessions:** the sandbox mount caches file content; after
editing a file already read by the sandbox, test against a fresh copy in /tmp.

**[5] SLM layer** — Ollama client (`edge/slm/client.py`), prompts, query
pipeline with intent classification + rule-based fallback when Ollama is
offline. Untested against live Phi-3 (no Ollama here) — fallback path IS
tested.

**[6] Cloud API** — SQLAlchemy models, JWT auth (worker/owner/admin), all
plan §11 endpoints, WebSocket alert stream (1s DB poll keeps <3s latency),
MQTT consumer thread, `api/seed.py` for demo data. VERIFIED: login + all
endpoints return correct data from 10 simulated days (8 regulars, churn risk
ranking works).

**[7] ML training scripts** — PRCC dataset loader with PK sampling +
batch-hard triplet loss, full fine-tune script (warmup + cosine decay, the 5
losses from the plan), cloth-changing evaluation protocol (C vs A+B),
threshold calibration (FAR/FRR sweep), trajectory transformer + synthetic
data generator + ADE/FDE training loop + monthly layout friction report.
NOT RUN — needs GPU + datasets (user action).

**[8] Frontends** — Owner dashboard (React/Vite/Recharts: overview,
heatmap grid, customer intelligence, Hinglish chat, notes feed) and worker
PWA (WebSocket alerts, browser notifications, voice-to-text notes via
hi-IN SpeechRecognition). Not built/run here (no npm install) — code only.

**[9] Infra + CI** — Dockerfiles (edge sim + API), mosquitto config,
TimescaleDB schema with hypertables + 90-day retention, Terraform
(ap-south-1: ECR, RDS, ECS Fargate, S3), Prometheus config, GitHub Actions.
NOTE: RDS has no TimescaleDB — main.tf documents the 3 options.

**[10] Tests: 24/24 PASSING.** Found 2 more real bugs while testing:
(a) `ts or time.time()` treated epoch 0 as None in gallery (falsy-zero trap),
(b) identity linker would link on a single ambiguous observation when the
candidate scored >0.8 — now capped at 0.7 when multiple people queue, forcing
multi-visit evidence accumulation.

### Session 1 final state
Everything in PROGRESS.md marked [x] is code-complete; [~] items need user
hardware/accounts. Next session: start with `git init`, then either PRCC
training (if dataset access arrived) or recording real test footage.
