"""A tiny OpenAI-compatible streaming server for tests (stdlib only)."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class MockServer:
    def __init__(self, tokens=10, delay=0.01, report_usage=True, fail_status=None):
        self.tokens = tokens
        self.delay = delay
        self.report_usage = report_usage
        self.fail_status = fail_status
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"body": body, "auth": self.headers.get("Authorization")})
                if outer.fail_status:
                    self.send_response(outer.fail_status)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"no")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                n = min(outer.tokens, body.get("max_tokens", outer.tokens))
                for i in range(n):
                    time.sleep(outer.delay)
                    chunk = {"choices": [{"delta": {"content": f"tok{i} "}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                if outer.report_usage and body.get("stream_options", {}).get("include_usage"):
                    usage = {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": n}}
                    self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
