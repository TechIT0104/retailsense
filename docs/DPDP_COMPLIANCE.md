# DPDP Act 2023 Compliance — RetailSense

Status of the plan §14 checklist, mapped to code:

| Requirement | Implementation | Status |
|---|---|---|
| No raw biometric (face) data stored | No face model anywhere; person crops are processed in-memory only, never persisted | ✅ by design |
| Embeddings anonymized, not reversible | 256-d identity vectors; no decoder exists; clothing branch discarded at inference | ✅ |
| Name linked only via self-provided billing data | `edge/pos_adapter/base.py` — link only from POS transactions | ✅ |
| Right to erasure | `POST /api/admin/customers/{id}/forget` + `edge/reid/deidentify.py` (3-layer: shift+freeze, deny-list, PII purge) | ✅ implemented, verify <5% re-match via `verify_forgotten()` |
| Retention: raw tracks 7 days | Edge `tracks` kept as ring buffer; cloud `position_samples` 90-day retention policy in `infra/sql/schema.sql` | ✅ (edge ring buffer: enforce in live deploy) |
| Audit log for de-identification | `audit_log` tables (edge + cloud), written on every forget | ✅ |
| In-store signage | Operational requirement — print and display: "This store uses anonymous computer vision analytics for store improvement. No facial recognition is used." | ⚠️ store owner action |

## Honest limitations (know these for interviews)

1. **Embedding reversibility:** we claim embeddings are "not reversible to
   images" — strictly, embedding inversion attacks exist in research. The
   defensible claim: embeddings are not *practically* reversible and are
   useless outside this system. Don't overclaim.
2. **De-ID is embedding-space, not model unlearning:** the CVPR 2025 paper
   retrains/shifts the model itself; we shift stored embeddings + deny-list.
   Functionally equivalent for a deployed gallery, but say "inspired by".
3. **Consent basis:** DPDP requires notice + legitimate use. Anonymous
   analytics generally OK with signage; the moment a name is linked via POS,
   that's personal data processing — the POS terms must cover it. Flag this
   to any real store before deploying.
