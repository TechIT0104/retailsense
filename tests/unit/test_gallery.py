import numpy as np
import pytest

from edge.reid.gallery import EmbeddingGallery


def unit(v):
    return v / np.linalg.norm(v)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def make_person(rng, dim=64):
    return unit(rng.standard_normal(dim).astype(np.float32))


def noisy(rng, base, scale=0.2):
    n = rng.standard_normal(base.shape).astype(np.float32)
    n *= scale / np.linalg.norm(n)
    return unit(base + n)


def test_same_person_matches_across_sightings(rng):
    g = EmbeddingGallery(match_threshold=0.75)
    p = make_person(rng)
    gid1, _, new1 = g.match_or_enroll(noisy(rng, p), ts=0)
    gid2, sim, new2 = g.match_or_enroll(noisy(rng, p), ts=100)
    assert new1 and not new2
    assert gid1 == gid2
    assert sim > 0.75


def test_different_people_get_different_ids(rng):
    g = EmbeddingGallery(match_threshold=0.75)
    gid1, _, _ = g.match_or_enroll(make_person(rng), ts=0)
    gid2, _, _ = g.match_or_enroll(make_person(rng), ts=1)
    assert gid1 != gid2


def test_exemplar_set_bounded(rng):
    g = EmbeddingGallery(match_threshold=0.5, max_exemplars=5)
    p = make_person(rng)
    gid, *_ = g.match_or_enroll(noisy(rng, p), ts=0)
    for i in range(20):
        g.match_or_enroll(noisy(rng, p), ts=i + 1)
    assert len(g.entries[gid].exemplars) <= 5


def test_prune_removes_stale_entries(rng):
    g = EmbeddingGallery(prune_hours=1)
    g.match_or_enroll(make_person(rng), ts=0)
    keep_gid, *_ = g.match_or_enroll(make_person(rng), ts=5000)
    removed = g.prune(now=7200)
    assert removed == 1
    assert keep_gid in g.entries


def test_deidentify_blocks_future_matching(rng):
    g = EmbeddingGallery(match_threshold=0.75)
    p = make_person(rng)
    gid, *_ = g.match_or_enroll(noisy(rng, p), ts=0)
    g.match_or_enroll(noisy(rng, p), ts=1)

    assert g.deidentify(gid)
    # probe: original person must no longer match their old identity
    matched_gid, _ = g.probe(noisy(rng, p))
    assert matched_gid != gid
    # and must NOT be silently re-enrolled (deny-list)
    res_gid, _, is_new = g.match_or_enroll(noisy(rng, p), ts=2)
    assert res_gid == "denied" and not is_new


def test_deidentify_does_not_affect_others(rng):
    g = EmbeddingGallery(match_threshold=0.75)
    p1, p2 = make_person(rng), make_person(rng)
    gid1, *_ = g.match_or_enroll(noisy(rng, p1), ts=0)
    gid2, *_ = g.match_or_enroll(noisy(rng, p2), ts=0)
    g.deidentify(gid1)
    matched, sim = g.probe(noisy(rng, p2))
    assert matched == gid2


def test_deid_match_rate_below_5pct(rng):
    """Plan §16 metric: post-de-ID match rate < 5%."""
    g = EmbeddingGallery(match_threshold=0.75)
    p = make_person(rng)
    gid, *_ = g.match_or_enroll(noisy(rng, p), ts=0)
    g.deidentify(gid)
    probes = [noisy(rng, p) for _ in range(50)]
    matches = sum(1 for e in probes if g.probe(e)[0] == gid)
    assert matches / len(probes) < 0.05
