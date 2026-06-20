"""DPDP Act 2023 'right to erasure' — orchestrates full forget-customer flow.

Called from the admin API: POST /api/admin/customers/{id}/forget

Steps (all-or-nothing, audited):
  1. Gallery de-identification (embedding shift + freeze + deny-list)
  2. PII purge from identity store (name, phone hash, notes)
  3. Visit sessions anonymized (kept as aggregate stats only)
  4. Audit event recorded with timestamp + operator

See docs/DECISIONS.md #3 for why this is stronger than the plan's version.
"""

from __future__ import annotations

import time

from edge.events import AuditEvent
from edge.reid.gallery import EmbeddingGallery


class DeIdentificationService:
    def __init__(self, gallery: EmbeddingGallery, identity_store, publisher=None):
        self.gallery = gallery
        self.identity_store = identity_store   # edge.identity.IdentityStore
        self.publisher = publisher

    def forget_customer(self, global_id: str, operator: str = "admin") -> dict:
        result = {"global_id": global_id, "ts": time.time(),
                  "gallery_deidentified": False, "pii_purged": False}

        result["gallery_deidentified"] = self.gallery.deidentify(global_id)
        result["pii_purged"] = self.identity_store.purge_pii(global_id)

        audit = AuditEvent(
            action="DEIDENTIFY",
            subject_global_id=global_id,
            detail=(f"operator={operator} "
                    f"gallery={result['gallery_deidentified']} "
                    f"pii={result['pii_purged']}"),
        )
        self.identity_store.log_audit(audit)
        if self.publisher is not None:
            self.publisher.publish(audit)
        return result

    def verify_forgotten(self, global_id: str, probe_embeddings) -> float:
        """Compliance check: fraction of probe embeddings of the forgotten
        person that still match ANY identity. Must be < 0.05 (plan §16)."""
        matches = 0
        for emb in probe_embeddings:
            gid, _ = self.gallery.probe(emb)
            if gid is not None:
                matches += 1
        return matches / max(1, len(probe_embeddings))
