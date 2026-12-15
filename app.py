#!/usr/bin/env python3
"""
Веб-интерфейс для image_to_vector: выбор фото, настройки, живое превью, скачивание SVG.

Запуск:  uv run python app.py        (или ./run.command)
Откроется браузер на http://127.0.0.1:<порт>. Сервер слушает только localhost.
"""
from __future__ import annotations

import json
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from image_to_vector import Options, vectorize

ROOT = Path(__file__).parent
MAX_UPLOAD = 60 * 1024 * 1024  # 60 МБ


def options_from_query(q: dict[str, list[str]]) -> Options:
    g = lambda k, d: q.get(k, [d])[0]
    clamp = lambda v, lo, hi: max(lo, min(hi, v))
    pick = lambda k, d, allowed: g(k, d) if g(k, d) in allowed else d
    thr = g("threshold", "")
    colors = int(g("colors", 0))
    return Options(
        engine=pick("engine", "vtracer", ("vtracer", "builtin")),
        mode="bw" if g("mode", "color") == "bw" else "color",
        colors=clamp(colors, 2, 128) if colors > 0 else None,
        threshold=int(thr) if thr not in ("", "auto") else None,
        invert=g("invert", "0") == "1",
        blur=clamp(int(g("blur", 0)), 0, 15),
        epsilon=clamp(float(g("epsilon", 1.0)), 0.0, 10.0),
        min_area=max(0.0, float(g("min_area", 4))),
        smooth=g("smooth", "1") == "1",
        corner=clamp(float(g("corner", 60)), 0.0, 180.0),
        scale=clamp(float(g("scale", 1.0)), 0.1, 4.0),
        vt_clustering=pick("clustering", "color-cluster", ("color-cluster", "watershed")),
        vt_hierarchical=pick("hierarchical", "stacked", ("stacked", "cutout")),
        vt_curve=pick("curve", "spline", ("spline", "polygon", "pixel")),
        vt_speckle=clamp(int(g("speckle", 4)), 0, 128),
        vt_color_precision=clamp(int(g("color_precision", 6)), 1, 8),
        vt_layer_difference=clamp(int(g("layer_difference", 16)), 0, 255),
        vt_length_threshold=clamp(float(g("length_threshold", 4.0)), 3.5, 10.0),
        vt_splice_threshold=clamp(int(g("splice_threshold", 45)), 0, 180),
        vt_simplify=clamp(float(g("simplify", 0)), 0.0, 10.0),
        vt_adaptive=g("adaptive", "0") == "1",
        vt_watershed_detail=clamp(int(g("watershed_detail", 128)), 1, 4096),
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # тише в консоли
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            page = ROOT / "index.html"
            if not page.is_file():
                page = ROOT / "ui.html"
            self._send(200, page.read_bytes(), "text/html; charset=utf-8")
        elif path == "/ui.html":
            self._send(200, (ROOT / "ui.html").read_bytes(), "text/html; charset=utf-8")
        elif path in ("/builtin-vectorize.js", "/vtracer-client.js"):
            self._send(200, (ROOT / path.lstrip("/")).read_bytes(),
                        "application/javascript; charset=utf-8")
        elif path.startswith("/vendor/"):
            rel = ROOT / path.lstrip("/")
            if rel.is_file():
                ctype = "application/wasm" if path.endswith(".wasm") else "application/javascript; charset=utf-8"
                self._send(200, rel.read_bytes(), ctype)
            else:
                self._send(404, b"not found", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/convert":
            return self._send(404, b"not found", "text/plain")
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > MAX_UPLOAD:
            return self._send(413, "Файл пустой или слишком большой".encode(), "text/plain; charset=utf-8")
        data = self.rfile.read(n)
        try:
            opt = options_from_query(parse_qs(url.query))
            t0 = time.perf_counter()
            svg = vectorize(data, opt)
            ms = (time.perf_counter() - t0) * 1000
        except Exception as e:  # noqa: BLE001
            return self._send(400, str(e).encode(), "text/plain; charset=utf-8")
        stats = {"ms": round(ms), "paths": svg.count("<path"), "bytes": len(svg.encode())}
        self._send(200, svg.encode(), "image/svg+xml",
                   {"X-Stats": json.dumps(stats), "Access-Control-Expose-Headers": "X-Stats"})


def free_port(preferred: int = 8700) -> int:
    for port in [preferred, *range(preferred + 1, preferred + 50)]:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return 0


def main() -> int:
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    port = int(pos[0]) if pos else free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"ImageToVector UI: {url}  (Ctrl+C — выход)")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.4, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nПока!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
