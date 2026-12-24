"""Download a public dataset safely, for the real-data scripts only.

The abkit package itself never touches the network. These rules apply here:
https only, an explicit list of allowed hosts (checked again on every
redirect), a timeout, a size cap, a few retries with growing pauses that
respect ``Retry-After``, and a SHA-256 check so a changed or tampered file is
refused. A file that is already on disk with the right hash is reused.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

USER_AGENT = "abkit/0.1.0"
ALLOWED_HOSTS = ("raw.githubusercontent.com", "huggingface.co")
ALLOWED_SUFFIXES = (".hf.co", ".huggingface.co")  # Hugging Face's file servers
TIMEOUT = 60
MAX_TRIES = 4
MAX_WAIT = 60.0


class FetchError(Exception):
    pass


def check_url(url: str) -> None:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.scheme != "https":
        raise FetchError(f"refusing non-https URL: {url}")
    if host not in ALLOWED_HOSTS and not host.endswith(ALLOWED_SUFFIXES):
        raise FetchError(f"host not on the allowlist: {host}")


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _retry_after(headers) -> float | None:
    value = headers.get("Retry-After") if headers is not None else None
    try:
        return min(MAX_WAIT, max(0.0, float(value))) if value else None
    except ValueError:
        return None


def fetch(
    url: str, dest: str, sha256: str, max_bytes: int, *, opener=None, sleep=time.sleep
) -> str:
    """Download ``url`` to ``dest`` unless it is already there. Returns
    "cached" or "downloaded"."""
    check_url(url)
    if os.path.isfile(dest) and sha256_of(dest) == sha256:
        return "cached"
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    opener = opener or urllib.request.build_opener(_CheckedRedirects)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last = "no attempt made"
    for attempt in range(MAX_TRIES):
        wait = min(MAX_WAIT, 2.0**attempt)
        try:
            with opener.open(request, timeout=TIMEOUT) as resp:
                fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(dest)))
                try:
                    digest = hashlib.sha256()
                    size = 0
                    with os.fdopen(fd, "wb") as out:
                        while chunk := resp.read(1 << 16):
                            size += len(chunk)
                            if size > max_bytes:
                                raise FetchError(f"{url} is larger than the {max_bytes} byte cap")
                            digest.update(chunk)
                            out.write(chunk)
                    if digest.hexdigest() != sha256:
                        raise FetchError(
                            f"{url} does not match the expected SHA-256 (got {digest.hexdigest()})"
                        )
                    os.replace(tmp, dest)
                    return "downloaded"
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code not in (429, 500, 502, 503, 504):
                break
            wait = _retry_after(exc.headers) or wait
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = str(getattr(exc, "reason", exc))
        if attempt < MAX_TRIES - 1:
            sleep(wait)
    raise FetchError(f"could not download {url}: {last}")
