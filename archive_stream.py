"""Read the official training archive through ordered, retryable HTTP ranges."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPException
from time import monotonic, sleep
from urllib.request import Request, urlopen


CHUNK_SIZE = 16 * 1024**2
PROGRESS_INTERVAL = 1024**3
TIMEOUT = 45


def fetch_range(url, etag, start, stop, total):
    headers = {"Range": f"bytes={start}-{stop - 1}", "If-Match": etag}
    expected_range = f"bytes {start}-{stop - 1}/{total}"
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=headers), timeout=TIMEOUT) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != expected_range
                    or response.headers.get("ETag") != etag
                ):
                    raise OSError(f"Invalid archive range response for {expected_range}")
                data = response.read(stop - start + 1)
            if len(data) != stop - start:
                raise OSError(f"Short archive range response for {expected_range}")
            return data
        except (OSError, HTTPException) as error:
            if attempt == 3:
                raise OSError(f"Could not read archive {expected_range}: {error}") from error
            sleep(2**attempt)


class RangeReader:
    def __init__(self, pool, url, etag, total, limit, workers):
        self.pool = pool
        self.url = url
        self.etag = etag
        self.total = total
        self.limit = limit
        self.offset = 0
        self.pending = []
        self.block = memoryview(b"")
        self.delivered = 0
        self.next_report = PROGRESS_INTERVAL
        self.started = monotonic()
        for _ in range(workers):
            self.submit()

    def submit(self):
        if self.offset == self.limit:
            return
        stop = min(self.limit, self.offset + CHUNK_SIZE)
        self.pending.append(self.pool.submit(
            fetch_range, self.url, self.etag, self.offset, stop, self.total,
        ))
        self.offset = stop

    def read(self, size):
        remaining = min(size, self.limit - self.delivered)
        if remaining == 0:
            return b""
        pieces = []
        while remaining:
            if not self.block:
                self.block = memoryview(self.pending.pop(0).result())
                self.submit()
            count = min(remaining, len(self.block))
            pieces.append(self.block[:count])
            self.block = self.block[count:]
            remaining -= count
            self.delivered += count
        if self.delivered >= self.next_report or self.delivered == self.limit:
            gib = 1024**3
            rate = self.delivered / (monotonic() - self.started) / 1024**2
            print(f"Read {self.delivered / gib:.2f}/{self.limit / gib:.2f} GiB at {rate:.1f} MiB/s", flush=True)
            self.next_report = self.delivered + PROGRESS_INTERVAL
        return b"".join(pieces)


@contextmanager
def open_remote_archive(url, max_bytes, workers):
    request = Request(url, method="HEAD")
    with urlopen(request, timeout=TIMEOUT) as response:
        total = int(response.headers["Content-Length"])
        etag = response.headers.get("ETag")
        if not etag or response.headers.get("Accept-Ranges") != "bytes":
            raise OSError("Archive server does not provide versioned byte ranges")
    limit = min(max_bytes, total) if max_bytes else total
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        yield RangeReader(pool, url, etag, total, limit, workers)
    finally:
        pool.shutdown(cancel_futures=True)
