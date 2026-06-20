import time

from edge.identity import IdentityStore
from edge.pos_adapter.base import (BillingObservation, IdentityLinker,
                                   Transaction)


def test_single_candidate_links_immediately():
    store = IdentityStore(":memory:")
    store.touch_customer("gid-1")
    linker = IdentityLinker(store, window_secs=30, min_confidence=0.8)
    now = time.time()
    linker.observe_billing(BillingObservation("gid-1", ts=now, dwell_secs=40,
                                              dist_to_counter=0.1))
    gid, conf = linker.process_transaction(Transaction(
        timestamp=now + 5, customer_name="Subhas", phone="9812345678"))
    assert gid == "gid-1"
    assert store.get_customer("gid-1")["name"] == "Subhas"


def test_ambiguous_queue_stays_pending():
    """Two people at billing -> no immediate link (DECISIONS #4)."""
    store = IdentityStore(":memory:")
    for g in ("gid-1", "gid-2"):
        store.touch_customer(g)
    linker = IdentityLinker(store, window_secs=30, min_confidence=0.8)
    now = time.time()
    linker.observe_billing(BillingObservation("gid-1", now, 20, 0.4))
    linker.observe_billing(BillingObservation("gid-2", now - 2, 22, 0.45))
    gid, conf = linker.process_transaction(Transaction(
        timestamp=now, customer_name="Meena", phone="9800000000"))
    assert gid is None          # not linked yet
    assert 0 < conf < 0.8       # but evidence recorded


def test_confidence_accumulates_across_days():
    store = IdentityStore(":memory:")
    store.touch_customer("gid-1")
    phash = Transaction(timestamp=0, phone="9811111111").phone_hash
    # simulate pending links on 3 distinct days
    base = time.time() - 3 * 86400
    for d in range(3):
        store.db.execute(
            "INSERT INTO pending_links (global_id, phone_hash, name, confidence, ts)"
            " VALUES (?,?,?,?,?)",
            ("gid-1", phash, "Ravi", 0.6, base + d * 86400))
    store.db.commit()
    conf = store.accumulated_link_confidence("gid-1", phash)
    assert conf >= 0.8  # 0.6 + 0.15*2


def test_phone_stored_as_hash_only():
    t = Transaction(timestamp=0, customer_name="X", phone="9876543210")
    assert t.phone_hash != "9876543210"
    assert len(t.phone_hash) == 64  # sha256 hex
