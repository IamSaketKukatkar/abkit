"""The downloader used by scripts/real_data.py. No test touches the network."""

import hashlib
import importlib.util
import io
import urllib.error
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "abkit_fetch", Path(__file__).parent.parent / "scripts" / "fetch.py"
)
fetch_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_mod)

URL = "https://raw.githubusercontent.com/example/repo/main/data.csv"
BODY = b"a,b\n1,2\n"
SHA = hashlib.sha256(BODY).hexdigest()


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def open(self, request, timeout=None):
        self.calls += 1
        assert timeout == fetch_mod.TIMEOUT
        assert request.get_header("User-agent") == "abkit/0.1.0"
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)


def http_error(code, retry_after=None):
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError(URL, code, "error", headers, None)


def test_only_https_and_allowlisted_hosts():
    fetch_mod.check_url(URL)
    fetch_mod.check_url("https://cdn-lfs.hf.co/some/file")
    for bad in (
        "http://raw.githubusercontent.com/x",
        "https://example.com/x",
        "https://raw.githubusercontent.com.evil.example/x",
        "https://evilhf.co/x",
        "file:///etc/hosts",
        "ftp://huggingface.co/x",
    ):
        with pytest.raises(fetch_mod.FetchError):
            fetch_mod.check_url(bad)
    with pytest.raises(fetch_mod.FetchError):
        fetch_mod._CheckedRedirects().redirect_request(
            None, None, 302, "", {}, "https://example.com/x"
        )


def test_download_then_cache(tmp_path):
    dest = tmp_path / "sub" / "data.csv"
    opener = FakeOpener(BODY)
    assert fetch_mod.fetch(URL, str(dest), SHA, 100, opener=opener) == "downloaded"
    assert dest.read_bytes() == BODY
    assert fetch_mod.fetch(URL, str(dest), SHA, 100, opener=FakeOpener()) == "cached"
    assert [p.name for p in dest.parent.iterdir()] == ["data.csv"]  # no temp files left


def test_wrong_hash_and_oversize_are_refused(tmp_path):
    dest = tmp_path / "data.csv"
    with pytest.raises(fetch_mod.FetchError, match="SHA-256"):
        fetch_mod.fetch(URL, str(dest), "0" * 64, 100, opener=FakeOpener(BODY))
    with pytest.raises(fetch_mod.FetchError, match="larger than"):
        fetch_mod.fetch(URL, str(dest), SHA, 4, opener=FakeOpener(BODY))
    assert not dest.exists() and list(tmp_path.iterdir()) == []


def test_retries_with_backoff_and_retry_after(tmp_path):
    waits = []
    opener = FakeOpener(http_error(429, "7"), http_error(503), TimeoutError("slow"), BODY)
    out = fetch_mod.fetch(URL, str(tmp_path / "d.csv"), SHA, 100, opener=opener, sleep=waits.append)
    assert out == "downloaded" and opener.calls == 4
    assert waits == [7.0, 2.0, 4.0]  # Retry-After honoured, then exponential backoff


def test_gives_up_after_bounded_tries_and_on_permanent_errors(tmp_path):
    waits = []
    opener = FakeOpener(*[urllib.error.URLError("no network")] * 4)
    with pytest.raises(fetch_mod.FetchError, match="no network"):
        fetch_mod.fetch(URL, str(tmp_path / "d.csv"), SHA, 100, opener=opener, sleep=waits.append)
    assert opener.calls == fetch_mod.MAX_TRIES and len(waits) == fetch_mod.MAX_TRIES - 1
    opener = FakeOpener(http_error(404))
    with pytest.raises(fetch_mod.FetchError, match="HTTP 404"):
        fetch_mod.fetch(URL, str(tmp_path / "d.csv"), SHA, 100, opener=opener, sleep=waits.append)
    assert opener.calls == 1  # a 404 is not retried
    with pytest.raises(fetch_mod.FetchError):
        fetch_mod.fetch("http://insecure.example/x", str(tmp_path / "d.csv"), SHA, 100)
