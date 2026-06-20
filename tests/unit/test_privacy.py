import numpy as np

from edge.identity import IdentityStore
from edge.reid.deidentify import DeIdentificationService
from edge.reid.gallery import EmbeddingGallery


def unit(v):
    return v / np.linalg.norm(v)


def test_full_forget_flow():
    rng = np.random.default_rng(1)
    gallery = EmbeddingGallery(match_threshold=0.75)
    store = IdentityStore(":memory:")

    p = unit(rng.standard_normal(64).astype(np.float32))

    def sight():
        n = rng.standard_normal(64).astype(np.float32)
        n *= 0.2 / np.linalg.norm(n)
        return unit(p + n)

    gid, *_ = gallery.match_or_enroll(sight(), ts=0)
    store.touch_customer(gid)
    store.link_identity(gid, "Subhas Sharma", "deadbeef")
    store.add_note(gid, "w1", "likes fresh eggs")

    svc = DeIdentificationService(gallery, store)
    result = svc.forget_customer(gid, operator="admin")

    assert result["gallery_deidentified"] and result["pii_purged"]
    c = store.get_customer(gid)
    assert c["name"] is None and c["phone_hash"] is None
    assert c["anonymized"] == 1
    assert store.notes_since(days=1) == []  # notes purged
    # audit trail exists
    rows = store.db.execute(
        "SELECT action, subject_id FROM audit_log").fetchall()
    assert rows == [("DEIDENTIFY", gid)]
    # compliance metric: <5% future match rate
    assert svc.verify_forgotten(gid, [sight() for _ in range(40)]) < 0.05


def test_spool_durability(tmp_path):
    from edge.transport.spool import DiskSpool
    s = DiskSpool(str(tmp_path))
    s.append("t/1", '{"a":1}')
    s.append("t/2", '{"b":2}')
    assert len(s) == 2
    drained = s.drain()
    assert drained == [("t/1", '{"a":1}'), ("t/2", '{"b":2}')]
    assert len(s) == 0
