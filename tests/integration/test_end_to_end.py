"""End-to-end: simulated store -> edge pipeline -> cloud ingest -> API."""

import json

import pytest

from edge.pipeline import run_simulation


@pytest.fixture(scope="module")
def sim_result():
    return run_simulation(days=12, verbose=False)


def test_identities_stable_across_days(sim_result):
    pipe, _ = sim_result
    # 8 regulars + ~30 casuals; identity count must be far below
    # total visits (which would indicate re-ID failure)
    total_visits = pipe.store.db.execute(
        "SELECT COUNT(*) FROM visit_sessions").fetchone()[0]
    assert len(pipe.gallery) < total_visits / 2
    assert len(pipe.gallery) >= 8


def test_regulars_detected(sim_result):
    pipe, _ = sim_result
    n = pipe.store.db.execute(
        "SELECT COUNT(*) FROM customers WHERE is_regular=1").fetchone()[0]
    assert n >= 5


def test_pos_linking_happened(sim_result):
    pipe, _ = sim_result
    n = pipe.store.db.execute(
        "SELECT COUNT(*) FROM customers WHERE name IS NOT NULL").fetchone()[0]
    assert n >= 1


def test_alerts_fired(sim_result):
    _, alerts = sim_result
    assert any(a.alert_type == "CHURN_RISK" for a in alerts)


def test_cloud_ingest_via_consumer(sim_result, tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import api.db
    import api.models
    import api.services.consumer as consumer

    eng = create_engine(f"sqlite:///{tmp_path}/cloud.db",
                        connect_args={"check_same_thread": False})
    session_factory = sessionmaker(bind=eng)
    monkeypatch.setattr(api.db, "engine", eng)
    monkeypatch.setattr(api.db, "SessionLocal", session_factory)
    monkeypatch.setattr(consumer, "SessionLocal", session_factory)
    api.db.Base.metadata.create_all(eng)

    pipe, _ = sim_result
    for ev in pipe.publisher.events:
        consumer.handle_event(json.loads(ev.to_json()))

    db = session_factory()
    try:
        n_customers = db.query(api.models.Customer).count()
        n_positions = db.query(api.models.PositionSample).count()
        assert n_customers >= 8
        assert n_positions > 100
    finally:
        db.close()
