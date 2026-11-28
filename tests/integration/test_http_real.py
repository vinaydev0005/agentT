"""The real urllib helpers, exercised against a local server (no internet needed)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tradingagent.adapters.http import default_get, default_post


class Handler(BaseHTTPRequestHandler):
    seen: dict = {}

    def log_message(self, *args) -> None:  # keep test output quiet
        pass

    def do_GET(self) -> None:
        Handler.seen["auth"] = self.headers.get("Authorization")
        code = 404 if self.path.startswith("/missing") else 200
        body = b"not found" if code == 404 else b'{"ok": true}'
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        Handler.seen["body"] = json.loads(self.rfile.read(length))
        Handler.seen["ctype"] = self.headers.get("Content-Type")
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"sent")


@pytest.fixture
def server():
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    thread.join()


def test_get_returns_status_and_body_and_sends_headers(server: str) -> None:
    assert default_get(f"{server}/ok", {"Authorization": "Bearer abc"}) == (200, '{"ok": true}')
    assert Handler.seen["auth"] == "Bearer abc"


def test_http_errors_are_returned_not_raised(server: str) -> None:
    assert default_get(f"{server}/missing", {}) == (404, "not found")


def test_post_sends_json(server: str) -> None:
    assert default_post(f"{server}/send", {"chat_id": "1", "text": "hi"}) == (200, "sent")
    assert Handler.seen["body"] == {"chat_id": "1", "text": "hi"}
    assert Handler.seen["ctype"] == "application/json"
