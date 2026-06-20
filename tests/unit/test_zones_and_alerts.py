import time

from edge.alerts import AlertEngine
from edge.identity import IdentityStore
from edge.zones import ZoneMap
from edge.zones.zones import point_in_polygon

SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_point_in_polygon():
    assert point_in_polygon((5, 5), SQUARE)
    assert not point_in_polygon((15, 5), SQUARE)


def test_zone_map_assignment():
    zm = ZoneMap({"cam0": {"dairy": SQUARE}})
    assert zm.get_zone("cam0", (5, 5)) == "dairy"
    assert zm.get_zone("cam0", (50, 50)) == "aisle"
    assert zm.get_zone("unknown_cam", (5, 5)) == "aisle"


def make_regular(store, gid="cust-1", n_visits=6, gap_days=1.0, end_ts=None):
    end_ts = end_ts or time.time()
    for i in range(n_visits):
        ts = end_ts - (n_visits - 1 - i) * gap_days * 86400
        store.touch_customer(gid, ts)
        store.start_session(gid, ts)
    return store.get_customer(gid)


def test_regular_detection():
    store = IdentityStore(":memory:")
    c = make_regular(store)
    assert c["is_regular"] == 1


def test_return_alert_fires_after_absence():
    store = IdentityStore(":memory:")
    now = time.time()
    make_regular(store, end_ts=now - 3 * 86400)
    engine = AlertEngine(store, churn_absent_days=2)
    alert = engine.on_entry("cust-1", previous_last_seen=now - 3 * 86400,
                            now=now)
    assert alert is not None
    assert alert.alert_type == "REGULAR_CUSTOMER_RETURN"
    # dedup: second call within the hour returns None
    assert engine.on_entry("cust-1", now - 3 * 86400, now=now) is None


def test_no_alert_for_non_regular():
    store = IdentityStore(":memory:")
    now = time.time()
    store.touch_customer("cust-9", now)
    store.start_session("cust-9", now)
    engine = AlertEngine(store)
    assert engine.on_entry("cust-9", now - 10 * 86400, now=now) is None


def test_churn_scan():
    store = IdentityStore(":memory:")
    now = time.time()
    make_regular(store, gid="vanisher", end_ts=now - 5 * 86400)
    engine = AlertEngine(store, churn_absent_days=2)
    alerts = engine.daily_churn_scan(now=now)
    assert len(alerts) == 1
    assert alerts[0].alert_type == "CHURN_RISK"
    # flag set -> not re-alerted tomorrow
    assert engine.daily_churn_scan(now=now + 86400) == []
