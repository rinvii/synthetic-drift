import numpy as np

from synthetic_drift.index_store import VectorIndex, merge_search


def test_merge_search_prefers_closer() -> None:
    dim = 4
    seed = VectorIndex(dim)
    synth = VectorIndex(dim)
    seed.add(np.array([[1, 0, 0, 0], [0.9, 0.1, 0, 0]], dtype=np.float32), ["s1", "s2"])
    synth.add(np.array([[0.2, 0.8, 0, 0]], dtype=np.float32), ["x1"])
    query = np.array([1, 0, 0, 0], dtype=np.float32)
    hits = merge_search(seed, synth, query, retrieve_k=4, top_k=2)
    assert len(hits) == 2
    assert hits[0][0] == "s1"
    assert hits[0][2] == "seed"
