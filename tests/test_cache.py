"""Tests for pipeline.cache.DiskCache — the shared on-disk fit cache."""
import numpy as np
import pandas as pd
import pytest

from pipeline.cache import DiskCache, key_string


KEY = ("garch", 1, 1, 1, pd.Timestamp("2020-01-03"), pd.Timestamp("2021-01-01"), "abc123")


class TestRoundTrip:
    def test_numpy_and_pandas_payload(self, tmp_path):
        cache = DiskCache(tmp_path)
        params = {"AAPL": np.arange(4, dtype=float)}
        panel = pd.DataFrame(np.arange(12, dtype=float).reshape(4, 3),
                             index=pd.date_range("2020-01-03", periods=4, freq="W-FRI"),
                             columns=["A", "B", "C"])
        cache[KEY] = (params, panel)

        got_params, got_panel = cache[KEY]
        assert np.allclose(got_params["AAPL"], params["AAPL"])
        pd.testing.assert_frame_equal(got_panel, panel)

    def test_missing_key(self, tmp_path):
        cache = DiskCache(tmp_path)
        assert KEY not in cache
        assert cache.get(KEY) is None
        assert cache.get(KEY, "fallback") == "fallback"
        with pytest.raises(KeyError):
            cache[KEY]

    def test_contains_and_len(self, tmp_path):
        cache = DiskCache(tmp_path)
        assert len(cache) == 0
        cache[KEY] = 1
        assert KEY in cache and len(cache) == 1
        cache[KEY] = 2                      # overwrite, not a second entry
        assert cache[KEY] == 2 and len(cache) == 1


class TestKinds:
    """A tuple key's first part files the entry in a subdirectory of its own."""

    def test_first_part_names_a_subdirectory(self, tmp_path):
        cache = DiskCache(tmp_path)
        cache[KEY] = 1
        cache[("characteristic", "panel", "2020-01-03")] = 2
        assert cache.path_for(KEY).parent == tmp_path / "garch"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["characteristic", "garch"]
        assert len(cache) == 2                      # len counts every kind

    def test_one_kind_can_be_dropped(self, tmp_path):
        import shutil
        cache = DiskCache(tmp_path)
        cache[KEY] = 1
        cache[("characteristic", "panel", "2020-01-03")] = 2
        shutil.rmtree(tmp_path / "characteristic")
        assert KEY in cache
        assert ("characteristic", "panel", "2020-01-03") not in cache

    def test_plain_key_stays_at_the_root(self, tmp_path):
        cache = DiskCache(tmp_path)
        cache["plain"] = 1
        assert cache.path_for("plain").parent == tmp_path
        assert cache["plain"] == 1


class TestKeys:
    def test_equal_content_maps_to_same_file(self, tmp_path):
        cache = DiskCache(tmp_path)
        rebuilt = ("garch", 1, 1, 1, pd.Timestamp("2020-01-03"),
                   pd.Timestamp("2021-01-01"), "abc123")
        assert rebuilt is not KEY
        assert cache.path_for(rebuilt) == cache.path_for(KEY)

        cache[KEY] = "value"
        assert rebuilt in cache
        assert cache[rebuilt] == "value"
        assert len(cache) == 1

    def test_different_content_maps_to_different_files(self, tmp_path):
        cache = DiskCache(tmp_path)
        other = ("garch", 1, 1, 1, pd.Timestamp("2020-01-03"),
                 pd.Timestamp("2021-01-01"), "def456")
        assert cache.path_for(other) != cache.path_for(KEY)

    def test_key_string_is_canonical(self):
        assert key_string(("a", 1)) == "a|1"
        assert key_string(["a", 1]) == "a|1"
        assert key_string("a") == "a"


class TestDurability:
    def test_no_temp_files_left_behind(self, tmp_path):
        cache = DiskCache(tmp_path)
        for i in range(5):
            cache[("k", i)] = np.arange(i + 1)
        assert list(tmp_path.rglob("*.tmp")) == []
        assert len(list(tmp_path.rglob("*.pkl"))) == 5

    def test_second_cache_sees_the_first_entries(self, tmp_path):
        first = DiskCache(tmp_path)
        first[KEY] = {"fitted": True}

        second = DiskCache(tmp_path)          # a fresh handle, as a worker opens
        assert KEY in second
        assert second[KEY] == {"fitted": True}
        assert len(second) == 1

    def test_directory_is_created(self, tmp_path):
        nested = tmp_path / "output" / "cache"
        cache = DiskCache(nested)
        assert nested.is_dir()
        cache[KEY] = 1
        assert cache.path_for(KEY).exists()
