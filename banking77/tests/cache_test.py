from banking77 import cache
from banking77.cache import cached


def test_cached_computes_once(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")
    calls = []

    def compute():
        calls.append(1)
        return {"x": [1, 2]}

    assert cached("thing", compute) == {"x": [1, 2]}
    assert cached("thing", compute) == {"x": [1, 2]}
    assert len(calls) == 1
    assert (tmp_path / "cache" / "thing.pkl").exists()
