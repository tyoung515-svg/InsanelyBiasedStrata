"""Windows end-to-end HTTP smoke test for unbiased-strata against fake-engine.py."""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "bin", "unbiased-strata.exe")
MODEL = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    ROOT, "third_party", "llama.cpp", "models", "ggml-vocab-qwen35.gguf"
)
FAKE = os.path.join(ROOT, "frontend", "tests", "fake-engine.py")
PORT = int(os.environ.get("PORT", "18935"))
URL = f"http://127.0.0.1:{PORT}"

env = os.environ.copy()
env["PYTHON"] = sys.executable
env["FAKE_TOKENS"] = "9707,11,1879,0"  # "Hello, world!" in Qwen vocab

proc = subprocess.Popen(
    [BIN, "--engine", FAKE, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
     "--alias", "fake", "--", "--max-context", "4096"],
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def get_json(path):
    with _OPENER.open(URL + path, timeout=10) as r:
        return r.status, json.loads(r.read().decode())

def post_json(path, body):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with _OPENER.open(req, timeout=15) as r:
        return r.status, json.loads(r.read().decode())

try:
    ready = False
    last_err = None
    for _ in range(30):
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"server exited early ({proc.returncode}):\n{out}")
        try:
            code, h = get_json("/health")
            if code == 200 and h.get("status") == "ok":
                ready = True
                break
        except Exception as exc:
            last_err = exc
        time.sleep(0.1)
    if not ready:
        proc.terminate()
        out, _ = proc.communicate(timeout=5)
        raise RuntimeError(f"server did not become healthy (last_err={last_err!r}):\n{out}")
    assert h["service"] == "strata" and h["loaded"] is True, f"bad /health: {h}"
    print("ok   /health:", h)

    code, m = get_json("/v1/models")
    assert code == 200 and m["data"][0]["id"] == "fake", f"bad /v1/models: {m}"
    print("ok   /v1/models:", m["data"][0]["id"])

    code, r = post_json("/v1/chat/completions", {
        "model": "fake",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32,
        "temperature": 0,
    })
    assert code == 200
    msg = r["choices"][0]["message"]["content"]
    assert msg == "Hello, world!", f"unexpected content: {msg!r}"
    assert r["choices"][0]["finish_reason"] == "stop"
    assert r["usage"]["completion_tokens"] == 4
    print("ok   non-streaming chat:", repr(msg))

    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps({
            "model": "fake",
            "stream": True,
            "messages": [{"role": "user", "content": "Say hello"}],
            "max_tokens": 32,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    done_marker = False
    with _OPENER.open(req, timeout=15) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if line == "data: [DONE]":
                done_marker = True
            elif line.startswith("data: {"):
                chunks.append(json.loads(line[6:]))
    joined = "".join(
        (c["choices"][0]["delta"].get("content") or "")
        for c in chunks if c.get("choices")
    )
    assert joined == "Hello, world!", f"unexpected stream: {joined!r}"
    assert done_marker, "missing [DONE]"
    assert chunks[-1]["usage"]["completion_tokens"] == 4 and chunks[-1]["choices"] == []
    print("ok   streaming chat:", repr(joined), f"({len(chunks)} chunks)")
    print("e2e_win: all checks passed")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
