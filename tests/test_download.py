"""Test the downloader against a small local server."""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import download_data

BODY = bytes(range(256)) * 400
MD5 = hashlib.md5(BODY).hexdigest()


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        ranges = []  # Range header of each request
        honour_range = True
        drop_first = False  # cut the first response short

        def do_GET(self):
            header = self.headers.get("Range")
            self.ranges.append(header)
            start = int(header[6:-1]) if header and self.honour_range else 0
            body = BODY[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.drop_first and len(self.ranges) == 1:
                body = body[:1000]
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield Handler, f"http://127.0.0.1:{httpd.server_port}/file"
    httpd.shutdown()
    httpd.server_close()


def get(url, dest, md5=MD5):
    download_data.download(url, dest, len(BODY), md5, retries=3, wait=0)


def test_fresh_download_then_skip(server, tmp_path):
    handler, url = server
    dest = tmp_path / "f.h5"
    get(url, dest)
    get(url, dest)
    assert dest.read_bytes() == BODY
    assert handler.ranges == [None]  # the second call made no request


def test_resumes_partial_file(server, tmp_path):
    handler, url = server
    dest = tmp_path / "f.h5"
    (tmp_path / "f.h5.part").write_bytes(BODY[:5000])
    get(url, dest)
    assert dest.read_bytes() == BODY
    assert handler.ranges == ["bytes=5000-"]


def test_restarts_when_server_ignores_range(server, tmp_path):
    handler, url = server
    handler.honour_range = False
    dest = tmp_path / "f.h5"
    (tmp_path / "f.h5.part").write_bytes(BODY[:5000])
    get(url, dest)
    assert dest.read_bytes() == BODY


def test_recovers_from_dropped_connection(server, tmp_path):
    handler, url = server
    handler.drop_first = True
    dest = tmp_path / "f.h5"
    get(url, dest)
    assert dest.read_bytes() == BODY
    assert len(handler.ranges) == 2 and handler.ranges[1] is not None


def test_bad_checksum_never_gets_final_name(server, tmp_path):
    _, url = server
    dest = tmp_path / "f.h5"
    with pytest.raises(SystemExit, match="checksum"):
        get(url, dest, md5="0" * 32)
    assert not dest.exists()
