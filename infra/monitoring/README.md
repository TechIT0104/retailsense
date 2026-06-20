# Monitoring

Metrics to track (plan §13):

| Metric | Source | Healthy |
|---|---|---|
| `reid_inference_latency_ms` (P50/P95/P99) | edge | P95 < 80ms |
| `detection_fps_per_camera` | edge | > 20 |
| `alert_delivery_latency_ms` | edge→API→WS | < 3000 |
| `slm_query_latency_ms` | edge SLM | < 5000 |
| `active_tracks_count` | edge | — |
| `gallery_size` | edge | bounded |
| `http_request_duration_seconds` | API (prometheus_client) | P95 < 300ms |

Grafana: add Prometheus datasource (http://prometheus:9090), import a basic
dashboard, panel per metric above. The API already exposes /metrics.
Edge metric instrumentation hook: add prometheus_client counters in
edge/pipeline.py `process_sighting` (left as a marked TODO for live mode).
