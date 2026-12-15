"""Test `predict` against a local mock of an OpenAI-compatible /chat/completions endpoint."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from conftest import write_rows
from ft_escape.predict import run_predict
from ft_escape.records import read_jsonl


class MockHandler(BaseHTTPRequestHandler):
    calls: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockHandler.calls.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        text = body["messages"][-1]["content"].upper()
        payload = {"choices": [{"message": {"role": "assistant", "content": f" {text} "},
                                "logprobs": {"content": [{"token": "A", "logprob": math.log(0.5)}, {"token": "B", "logprob": math.log(0.8)}]}}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), MockHandler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_predict_writes_predictions_and_resumes(server, tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")
    MockHandler.calls.clear()
    split = write_rows(tmp_path / "test.jsonl", [{"id": f"r{i}", "messages": [{"role": "user", "content": f"msg {i}"}], "target": "x"}
                                                 for i in range(5)])
    out = tmp_path / "preds.jsonl"
    counts = run_predict(split, out, model="ft:gpt-4.1-mini:demo", base_url=server, api_key_env="TEST_KEY", concurrency=2, limit=3)
    assert counts == {"rows": 3, "cached": 0, "written": 3, "errors": 0}
    rows = {r["id"]: r for r in read_jsonl(out)}
    assert rows["r1"]["prediction"] == "MSG 1" and math.isclose(rows["r1"]["confidence"], 0.4)
    call = MockHandler.calls[0]
    assert call["path"] == "/v1/chat/completions" and call["auth"] == "Bearer sk-test"
    assert call["body"]["model"] == "ft:gpt-4.1-mini:demo" and call["body"]["temperature"] == 0 and call["body"]["logprobs"] is True
    again = run_predict(split, out, model="m", base_url=server, api_key_env="TEST_KEY")
    assert again == {"rows": 5, "cached": 3, "written": 2, "errors": 0} and len(read_jsonl(out)) == 5


def test_predict_requires_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(SystemExit):
        run_predict(tmp_path / "x.jsonl", tmp_path / "o.jsonl", model="m", api_key_env="MISSING_KEY")
