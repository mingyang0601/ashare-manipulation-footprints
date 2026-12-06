"""Polite HTTP helper with retries for csrc.gov.cn (connections from abroad reset often). Thread-safe."""
import random
import threading
import time

import requests

UA = "Mozilla/5.0 (research-scraper; academic use)"
_local = threading.local()


def _session():
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": UA})
        _local.s = s
    return s


def get(url, *, tries=6, timeout=60, sleep=(0.6, 1.4), **kw):
    last = None
    for i in range(tries):
        try:
            r = _session().get(url, timeout=timeout, allow_redirects=True, **kw)
            if r.status_code == 200:
                time.sleep(random.uniform(*sleep))
                return r
            last = RuntimeError(f"HTTP {r.status_code} for {url}")
            if r.status_code in (403, 404, 407):
                break
        except Exception as e:  # connection resets are common
            last = e
        time.sleep(2 * (i + 1) + random.random())
    raise last
