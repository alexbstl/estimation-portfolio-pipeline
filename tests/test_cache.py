"""Tests for pipeline.cache.DiskCache — the shared on-disk fit cache."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.cache import DiskCache, array_digest, key_string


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


class TestArrayDigest:
    """The digest that makes a fit key depend on the data it was fitted to.

    Before it existed, a price re-download left every cached panel and GARCH
    fit for the same window dates and universe reachable under its old key, so
    a stale fit was served silently — see ``pipeline.cache.array_digest``.
    """

    def test_same_data_same_digest(self):
        frame = pd.DataFrame(np.arange(12, dtype=float).reshape(4, 3),
                             index=pd.date_range("2020-01-03", periods=4, freq="W-FRI"),
                             columns=["A", "B", "C"])
        assert array_digest(frame) == array_digest(frame.copy())
        # A DataFrame and its values are the same numbers, so the same digest:
        # the labels are in the key's other parts, not in this one.
        assert array_digest(frame) == array_digest(frame.to_numpy())

    def test_one_changed_return_changes_the_digest(self):
        frame = pd.DataFrame(np.arange(12, dtype=float).reshape(4, 3))
        refreshed = frame.copy()
        refreshed.iloc[2, 1] += 1e-9        # one bar re-adjusted by the vendor
        assert array_digest(refreshed) != array_digest(frame)

    def test_shape_is_part_of_it(self):
        flat = np.arange(6, dtype=float)
        assert array_digest(flat) != array_digest(flat.reshape(2, 3))

    def test_several_arrays_are_hashed_in_order(self):
        a, b = np.arange(3, dtype=float), np.arange(3, 6, dtype=float)
        assert array_digest(a, b) != array_digest(b, a)
        assert array_digest(a, b) == array_digest(a, b)

    def test_stable_across_processes(self):
        """No ``hash()`` anywhere in it: a worker and the next run must agree.

        Run in a fresh interpreter with hash randomisation forced on, which is
        what breaks ``hash()`` of a str or a tuple between processes.
        """
        import os
        import subprocess
        import sys

        script = (
            "import numpy as np;"
            "from pipeline.cache import array_digest;"
            "print(array_digest(np.arange(12, dtype=float).reshape(4, 3)))"
        )
        env = {**os.environ, "PYTHONHASHSEED": "random"}
        root = Path(__file__).resolve().parents[1]
        out = [subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                              capture_output=True, text=True, check=True).stdout.strip()
               for _ in range(2)]
        assert out[0] == out[1]
        assert out[0] == array_digest(np.arange(12, dtype=float).reshape(4, 3))


class TestNamespaces:
    """A fit is only reusable by the code that produced it (audit A17-R2).

    Each kind's entries are filed under a namespace hashed from the sources
    and packages that kind is fitted by, so a change to either is a cold
    cache for that kind and for no other.
    """

    def test_entries_are_filed_under_their_kinds_namespace(self, tmp_path):
        cache = DiskCache(tmp_path, namespaces={"garch": "ns1"})
        cache[KEY] = 1
        assert cache.path_for(KEY).parent == tmp_path / "garch" / "ns1"
        assert len(cache) == 1
        assert KEY not in DiskCache(tmp_path, namespaces={"garch": "ns2"})

    def test_a_kind_without_a_fit_identity_is_refused(self, tmp_path):
        cache = DiskCache(tmp_path, namespaces={"garch": "ns1"})
        with pytest.raises(KeyError, match="no fit identity declared"):
            cache[("undeclared", 1)] = 1

    def test_every_persisted_kind_is_declared_and_its_sources_exist(self):
        from pipeline import run_manifest
        kinds = [fit.kind for fit in run_manifest.FIT_IDENTITIES]
        assert sorted(kinds) == ["characteristic", "garch"]
        for fit in run_manifest.FIT_IDENTITIES:
            for source in fit.sources:
                assert (run_manifest.REPO_ROOT / source).is_file(), source

    def test_a_changed_source_moves_only_its_own_kind(self, tmp_path):
        from pipeline import run_manifest
        from pipeline.cache import FitIdentity
        (tmp_path / "pipeline").mkdir()
        (tmp_path / "pipeline" / "a.py").write_text("A = 1\n")
        (tmp_path / "pipeline" / "b.py").write_text("B = 1\n")
        fits = (FitIdentity("one", ("pipeline/a.py",), ("numpy",)),
                FitIdentity("two", ("pipeline/b.py",), ("numpy",)))
        before = run_manifest.fit_cache_namespaces(tmp_path, fits)
        (tmp_path / "pipeline" / "a.py").write_text("A = 2\n")
        after = run_manifest.fit_cache_namespaces(tmp_path, fits)
        assert before["one"] != after["one"]
        assert before["two"] == after["two"]

    def test_a_changed_package_version_moves_the_namespace(self, tmp_path):
        """A fit made by another arch or numpy is not the same fit (A17-R3)."""
        from unittest.mock import patch
        from pipeline import run_manifest
        fit = run_manifest.GarchIdioVar.FIT
        before = run_manifest.fit_namespace(fit)
        real = run_manifest.package_version
        with patch.object(run_manifest, "package_version",
                          side_effect=lambda p: "99.0" if p == "arch" else real(p)):
            assert run_manifest.fit_namespace(fit) != before
        assert run_manifest.fit_namespace(fit) == before

    def test_changed_fitter_is_not_served_old_parameters(self, tmp_path):
        """The validator's controlled reproduction, through the real cache API.

        The GARCH fitter's source changes; a warm cache must then return what
        the *new* fitter returns, exactly as an empty cache does. The fitter
        itself is replaced by a stub so the test isolates invalidation.
        """
        from unittest.mock import patch
        from pipeline import run_manifest
        from pipeline.cache import FitIdentity
        from pipeline.estimation.idio import GarchIdioVar

        source = tmp_path / "source"
        (source / "pipeline").mkdir(parents=True)
        fitter_source = source / "pipeline" / "garch.py"
        fitter_source.write_text("VERSION = 1\n")
        fits = (FitIdentity("garch", ("pipeline/garch.py",), ("numpy", "arch")),)
        residuals = pd.DataFrame({"A": [.01, -.02, .03, -.01]},
                                 index=pd.date_range("2020-01-01", periods=4))

        def refit(cache, answer):
            model = GarchIdioVar()
            model.prepare({}, cache=cache)
            with patch("pipeline.estimation.idio.fit_garch_parallel",
                       return_value=(None, {"A": answer})):
                model._refit(residuals, ["A"])
            return model._params

        old_cache = DiskCache(tmp_path / "cache",
                              run_manifest.fit_cache_namespaces(source, fits))
        assert refit(old_cache, "old parameters") == {"A": "old parameters"}
        assert refit(old_cache, "never asked") == {"A": "old parameters"}   # warm hit

        fitter_source.write_text("VERSION = 2\n")
        warm = DiskCache(tmp_path / "cache", run_manifest.fit_cache_namespaces(source, fits))
        cold = DiskCache(tmp_path / "cold-cache",
                         run_manifest.fit_cache_namespaces(source, fits))
        assert refit(warm, "new parameters") == refit(cold, "new parameters") \
            == {"A": "new parameters"}
