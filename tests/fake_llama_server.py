#!/usr/bin/env python3
"""Stand-in for llama-server: answers every line with "譯文" and its number

Started with a model file that contains "broken", it stops like llama-server does
when the GPU has too little memory.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (name set by http.server)
        self.answer({"status": "ok"})

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        lines = json.loads(body["messages"][-1]["content"])["lines"]
        reply = json.dumps(
            {n: {"source": s, "translation": f"譯文{n}"} for n, s in lines.items()}
        )
        self.answer({"choices": [{"message": {"content": reply}}]})

    def answer(self, data):
        content = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


if __name__ == "__main__":
    arguments = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    if "broken" in Path(arguments["--model"]).read_text():
        sys.exit("unable to allocate CUDA0 buffer")
    HTTPServer(("127.0.0.1", int(arguments["--port"])), Handler).serve_forever()
