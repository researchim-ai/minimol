"""Bounded read-only ZIP inventory/member access via validated HTTP byte ranges."""

import io
import re


class RangeZipReader(io.RawIOBase):
    def __init__(self, url, size, max_transfer=524288, fetch=None):
        super().__init__()
        if size < 22 or max_transfer < 22:
            raise ValueError("positive archive size and metadata budget required")
        self.url, self.size, self.max_transfer = url, size, max_transfer
        self.position, self.transferred = 0, 0
        self.requests = []
        self._chunks = []
        self._fetch = fetch
        self._etag = None

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = (
            offset
            if whence == 0
            else self.position + offset
            if whence == 1
            else self.size + offset
            if whence == 2
            else -1
        )
        if not 0 <= position <= self.size:
            raise ValueError("seek outside archive")
        self.position = position
        return position

    def _http(self, start, end):
        import requests

        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self._etag:
            headers["If-Match"] = self._etag
        # Never consume a full-body200 response when a server ignores Range.
        with requests.get(self.url, headers=headers, stream=True, timeout=30) as response:
            if response.status_code != 206:
                raise ValueError("server did not honor byte-range request; bulk download refused")
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if not match or tuple(map(int, match.groups())) != (start, end, self.size):
                raise ValueError("unexpected Content-Range/source size")
            etag = response.headers.get("ETag")
            if self._etag and etag and etag != self._etag:
                raise ValueError("archive changed during range audit")
            self._etag = etag or self._etag
            return response.raw.read(end - start + 2)

    def read(self, size=-1):
        size = (
            self.size - self.position
            if size is None or size < 0
            else min(size, self.size - self.position)
        )
        if size == 0:
            return b""
        start, end = self.position, self.position + size
        for offset, chunk in self._chunks:
            if offset <= start and end <= offset + len(chunk):
                self.position = end
                return chunk[start - offset : end - offset]
        if self.transferred + size > self.max_transfer:
            raise ValueError("range audit transfer budget exceeded")
        data = (self._fetch or self._http)(start, end - 1)
        self.transferred += len(data)
        self.requests.append({"start": start, "end": end - 1, "bytes": len(data)})
        if len(data) != size or self.transferred > self.max_transfer:
            raise ValueError("range response length/budget mismatch")
        self._chunks.append((start, data))
        self.position = end
        return data
