"""Remote ZIP members over HTTP range requests (a local server), cache and safety."""
import http.server
import threading
import zipfile

import pytest

from doraware.worlds.plugins.plateau.fetch import RemoteZip


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    data = b""
    ranges = 0

    def log_message(self, *args):
        pass

    def _headers(self, code, length, extra=()):
        self.send_response(code)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()

    def do_HEAD(self):
        self._headers(200, len(self.data))

    def do_GET(self):
        r = self.headers.get("Range")
        if not r:
            self._headers(200, len(self.data))
            self.wfile.write(self.data)
            return
        a, b = (int(x) for x in r.split("=")[1].split("-"))
        type(self).ranges += 1
        self._headers(206, b - a + 1, [("Content-Range", f"bytes {a}-{b}/{len(self.data)}")])
        self.wfile.write(self.data[a:b + 1])


@pytest.fixture()
def server(tmp_path):
    z = tmp_path / "city.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.writestr("udx/bldg/a.gml", "A" * 100000)
        f.writestr("udx/bldg/tex/1.jpg", b"\xff\xd8x")
        f.writestr("udx/bldg/tex/2.jpg", b"\xff\xd8y")
        f.writestr("udx/bldg/big.gml", "B" * 3_000_000)
        f.writestr("udx/evil/../../../../evil.txt", "x")
    _RangeHandler.data = z.read_bytes()
    _RangeHandler.ranges = 0
    httpd = http.server.HTTPServer(("127.0.0.1", 0), _RangeHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/city.zip"
    httpd.shutdown()


def test_members_are_fetched_with_ranges_and_cached(server, tmp_path):
    rz = RemoteZip(server, tmp_path / "cache", log=lambda s: None)
    files = rz.fetch(["udx/bldg/a.gml", "udx/bldg/tex"])
    assert [f.name for f in files] == ["a.gml", "1.jpg", "2.jpg"]
    assert files[0].read_text() == "A" * 100000 and files[2].read_bytes() == b"\xff\xd8y"
    assert 0 < _RangeHandler.ranges and not (rz.local("udx/bldg") / "big.gml").exists()   # only what was asked
    n = _RangeHandler.ranges
    again = RemoteZip(server, tmp_path / "cache", log=lambda s: None)
    assert again.fetch(["udx/bldg/a.gml", "udx/bldg/tex"]) == files and _RangeHandler.ranges == n   # cached
    other = RemoteZip(server + "?v=2", tmp_path / "cache", log=lambda s: None)
    assert other.dir != rz.dir                                                 # another URL, another cache


def test_members_outside_the_cache_are_refused(server, tmp_path):
    rz = RemoteZip(server, tmp_path / "cache", log=lambda s: None)
    with pytest.raises(ValueError, match="outside the cache"):
        rz.fetch(["udx/evil"])
    assert not (tmp_path / "evil.txt").exists()
    with pytest.raises(FileNotFoundError):
        rz.fetch(["udx/none"])
