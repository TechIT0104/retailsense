# Architecture Decisions & Deviations from the Original Plan

These are deliberate changes/additions made during implementation. Each one is
interview-defensible — read these before any interview, they ARE the talking points.

---

## 1. MQTT as default transport, Kafka optional (plan said Kafka)

**Deviation.** The plan mandates Kafka for edge→cloud events. For a single store
emitting maybe 10–50 events/second, Kafka is heavy: it needs Zookeeper/KRaft, ~1GB+
RAM, and operational care. MQTT (Mosquitto) uses ~10MB RAM, is the industry standard
for IoT edge devices, and supports QoS levels for delivery guarantees.

**Implementation:** `edge/transport/` defines a `Publisher` interface with both
`MqttPublisher` and `KafkaPublisher`. Default is MQTT. Switch via config.

**Interview line:** "I evaluated Kafka but chose MQTT for the edge link because the
event volume per store is tiny and edge RAM is constrained; Kafka remains the right
choice if aggregating hundreds of stores cloud-side, which is why the cloud consumer
is transport-agnostic."

## 2. Simulation mode (not in plan — added)

The plan has no way to develop/demo without cameras and a Jetson. Added
`edge/simulation/` — a synthetic store simulator that generates moving people with
persistent identities, clothing changes across "days", and POS transactions. The
ENTIRE pipeline (tracking → re-ID → zones → identity graph → alerts → analytics →
dashboard) runs against it. This is also how the unit/integration tests work.

Run: `python -m edge.pipeline --simulate`

## 3. De-ID fix: perturbation alone is insufficient (plan's §4.6 has a bug)

**The plan's approach breaks:** it perturbs ONE stored embedding, but the gallery
keeps a *running average across sightings*. The next genuine sighting of that person
would partially restore the original direction, and matching resumes. Also, the
person re-enters the store, fails to match, and is silently assigned a NEW global ID
— so tracking continues under a fresh identity, which violates the *spirit* of
erasure.

**Implemented instead (three layers):**
1. Perturb + freeze: embedding is shifted orthogonally AND the gallery entry is
   marked `anonymized` — no further updates allowed.
2. Blocklist: the ORIGINAL embedding is moved to a deny-list; future crops matching
   the deny-list above threshold are deliberately NOT enrolled as new identities for
   a configurable cooling period — prevents silent re-enrollment.
3. PII purge: name, phone hash, notes are hard-deleted; visit sessions are kept only
   as anonymous aggregates. Audit event written for DPDP.

## 4. POS identity linking: handle the ambiguous case (plan ignores it)

Plan links identity only when exactly ONE track is in the billing zone. In a real
store there are often 2–3 people queuing. Implemented probabilistic linking:
candidates are scored by (a) proximity to counter centroid, (b) dwell stationarity,
(c) repeated co-occurrence across visits (if anonymous ID X appears at billing
within ±30s of phone hash Y on 3 different days, link confidence accumulates).
Links below confidence 0.8 stay pending rather than wrong.

## 5. Embedding gallery: running average → exemplar set

A single running-average embedding drifts (the plan even names drift as a "hardest
problem" without solving it). Implemented a bounded exemplar set per identity
(default K=10, diversity-pruned: a new embedding replaces the most redundant
exemplar, not the oldest). Matching = max similarity over exemplars. This is
standard practice in long-term re-ID and directly answers the drift question.

## 6. SQLite with WAL mode on edge + hourly sync (plan was vague: "SQLite or Postgres")

Chose SQLite/WAL for edge: zero ops, survives power cuts (common in Indian retail),
single file backup. The sync layer (`edge/sync.py`) is idempotent (UPSERT on UUIDs)
so a failed sync can simply rerun.

## 7. Added: graceful degradation everywhere

Every external dependency (Ollama, MQTT broker, POS files, GPU) has a fallback:
rule-based SLM answers, local event spooling to disk when broker is down, ONNX/CPU
inference when no TensorRT. An edge system in a kirana store WILL face outages;
the plan never addressed this. The spool-and-replay logic is in `edge/transport/spool.py`.

## 8. Honest framing of "implements CVPR 2025 paper"

The de-ID module implements the *problem formulation* (make re-ID forget a person
without retraining) with an embedding-space method, not the paper's exact
variation-guided identity shift training procedure (which requires model retraining
infrastructure). Say "inspired by / implements the problem from" in interviews —
overstating this WILL get caught by a good interviewer.

## 10. Plan bug: 24-hour gallery pruning (§4.3) breaks the whole product

The plan says "Prune gallery entries not seen in 24 hours (they've left the
store)". But the gallery is the ONLY link between a person today and the same
person tomorrow. Pruning at 24h means every customer is brand-new every day —
`visit_count` never accumulates, `is_regular` is never set, churn detection
never fires. Found empirically: the 14-day simulation produced 0 regulars
until this was fixed. Default changed to 30 days; a separate in-store "active
tracks" structure can still be short-lived. Interview gold: "the reference
plan had a subtle design bug that I caught with an end-to-end simulation."

## 9. Threshold calibration script added

The plan hardcodes cosine threshold 0.75. Added `ml/reid/calibrate_threshold.py`
that sweeps thresholds on a validation set and reports the FAR/FRR curve, so the
number you quote in interviews comes from YOUR data, not a guess.
