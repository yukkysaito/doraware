"""Download selected members of a remote ZIP archive with HTTP range requests.

PLATEAU publishes each city as one large ZIP (hundreds of MB). A world needs a
few tiles of it, so only the archive's central directory and the needed
members are downloaded (``Range`` requests; the server must support them).
Extracted members are cached under ``<cache>/downloads/<archive name>-<url hash>/`` and
verified by the ZIP's CRC-32 on extraction, so a later ``prepare`` works
offline and a corrupt download is never used. The URL may also be a local
file (a path or ``file://``), e.g. an archive downloaded by hand.
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Iterable, List, Optional

USER_AGENT = "doraware-world-prepare (+https://github.com/yukkysaito/doraware)"
TIMEOUT = 60.0


class _HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests."""

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        self.requests = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            if r.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise RuntimeError(f"{url}: the server does not support range requests")
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT,
                                                        "Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            if r.status != 206:
                raise RuntimeError(f"{self.url}: expected a partial response (206), got {r.status}")
            data = r.read()
        self.requests += 1
        if len(data) != n:
            raise RuntimeError(f"{self.url}: short read ({len(data)} of {n} bytes)")
        b[:n] = data
        self.pos += n
        return n


class RemoteZip:
    """Members of the ZIP at ``url``, cached in ``cache_root / <archive name>``."""

    def __init__(self, url: str, cache_root: Path, log: Callable[[str], None] = print):
        self.url = url
        digest = hashlib.sha1(url.encode()).hexdigest()[:10]      # a republished archive is a new cache
        self.dir = Path(cache_root) / f"{Path(urllib.parse.urlparse(url).path).stem}-{digest}"
        self.log = log
        self._zip: Optional[zipfile.ZipFile] = None
        self._file: Optional[_HttpRangeFile] = None

    def _open(self) -> zipfile.ZipFile:
        if self._zip is None:
            parsed = urllib.parse.urlparse(self.url)
            if parsed.scheme in ("", "file"):
                self._zip = zipfile.ZipFile(urllib.request.url2pathname(parsed.path))
                return self._zip
            self._file = _HttpRangeFile(self.url)
            self._zip = zipfile.ZipFile(io.BufferedReader(self._file, buffer_size=1 << 20))
            self.log(f"remote archive {self.url}: {self._file.size / 1e6:.0f} MB, "
                     f"{len(self._zip.infolist())} entries (only the needed members are downloaded)")
        return self._zip

    def names(self) -> List[str]:
        listing = self.dir / ".listing"
        if listing.is_file():
            return listing.read_text(encoding="utf-8").splitlines()
        names = self._open().namelist()
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = listing.with_name(".listing.part")
        tmp.write_text("\n".join(names), encoding="utf-8")
        os.replace(tmp, listing)                                   # never a truncated listing
        return names

    def local(self, member: str) -> Path:
        """Where ``member`` (a file or a directory) is cached; refuses names that
        would leave the cache directory (absolute, ``..``)."""
        root = self.dir.resolve()
        path = (self.dir / member.rstrip("/")).resolve()
        if path != root and root not in path.parents:
            raise ValueError(f"{self.url}: archive member {member!r} points outside the cache")
        return path

    def fetch(self, members: Iterable[str]) -> List[Path]:
        """Download ``members`` (files, or directories with everything under them)
        unless cached; returns the local paths of all their files."""
        names = set(self.names())
        out = []
        for m in members:
            if m in names and not m.endswith("/"):
                wanted = [m]
            else:
                prefix = m.rstrip("/") + "/"
                wanted = sorted(n for n in names if n.startswith(prefix) and not n.endswith("/"))
                if not wanted:
                    raise FileNotFoundError(f"{self.url}: no member {m!r}")
            for name in wanted:
                path = self.local(name)
                if not path.is_file():
                    z = self._open()
                    tmp = path.with_name(path.name + ".part")
                    tmp.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(name) as src, open(tmp, "wb") as dst:   # ZipExtFile checks the CRC-32
                        shutil.copyfileobj(src, dst, 1 << 20)
                    tmp.replace(path)
                out.append(path)
        return out

    def stream(self, member: str):
        """A binary file object of ``member``: the cached file if there is one, else
        the member read from the archive without storing it (for large members of
        which only a part is kept, e.g. the terrain). The ZIP member's CRC-32 is
        checked when it has been read to the end."""
        path = self.local(member)
        if path.is_file():
            return open(path, "rb")
        if member not in set(self.names()):
            raise FileNotFoundError(f"{self.url}: no member {member!r}")
        return self._open().open(member)

    @property
    def requests(self) -> int:
        return self._file.requests if self._file else 0
