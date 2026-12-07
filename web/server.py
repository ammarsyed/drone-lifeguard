# Local website for the drone lifeguard project: live demo + results.
#   .venv/bin/python web/server.py            (then open http://localhost:8000)
#   .venv/bin/python web/server.py --port 8050
# Standard library only. /api/run runs the real simulator (sim/) for all four methods.
import argparse
import gzip
import json
import mimetypes
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
for p in (str(ROOT), str(WEB)):
    if p not in sys.path:
        sys.path.insert(0, p)

import demo_data  # noqa: E402  (needs the paths above)

STATIC = {
    "/figures/": ROOT / "figures",
    "/media/": ROOT / "media",
}
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("video/mp4", ".mp4")

POOL = None
CACHE = {}               # params tuple -> gzipped json bytes (+ raw size)
LOCK = threading.Lock()
PENDING = {}             # params tuple -> threading.Event (so two clicks don't run twice)

# slider limits (same as the controls in index.html)
LIMITS = dict(sun_el=(5.0, 85.0), sun_az=(0.0, 360.0), wind=(0.0, 14.0), hs=(0.1, 2.0))


def parse_params(qs):
    def num(name, default, cast=float):
        try:
            v = cast(qs.get(name, [default])[0])
        except (TypeError, ValueError):
            v = default
        if name in LIMITS:
            lo, hi = LIMITS[name]
            v = min(max(v, lo), hi)
        return v
    seed = num("seed", 1004, int)
    seed = min(max(seed, 0), 10**6)
    return (seed, round(num("sun_el", 35.0), 1), round(num("sun_az", 90.0), 1),
            round(num("wind", 6.0), 1), round(num("hs", 0.8), 2))


def run_all(params):
    """Runs the four methods in parallel and returns (gzipped json, raw size, seconds)."""
    with LOCK:
        if params in CACHE:
            return CACHE[params]
        ev = PENDING.get(params)
        owner = ev is None
        if owner:
            ev = PENDING[params] = threading.Event()
    if not owner:
        ev.wait()
        return CACHE[params]
    try:
        t0 = time.time()
        runs = list(POOL.map(demo_data.run_method, demo_data.METHODS, [params] * 4))
        secs = time.time() - t0
        body = json.dumps(dict(scene=demo_data.scene_info(params), runs=runs, seconds=round(secs, 2)),
                          separators=(",", ":")).encode()
        out = (gzip.compress(body, 6), len(body), secs)
        with LOCK:
            CACHE[params] = out
        return out
    finally:
        with LOCK:
            PENDING.pop(params, None)
        ev.set()


class Handler(BaseHTTPRequestHandler):
    server_version = "LifeguardDemo/1.0"

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/run":
            return self.api_run(parse_qs(url.query))
        return self.static(url.path)

    def do_HEAD(self):
        return self.do_GET()

    def api_run(self, qs):
        params = parse_params(qs)
        try:
            gz, raw, secs = run_all(params)
        except Exception as e:  # show the error in the page instead of hanging
            body = json.dumps(dict(error=f"{type(e).__name__}: {e}")).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        print(f"run {params}: {secs:.2f} s, {raw / 1e6:.2f} MB json ({len(gz) / 1e6:.2f} MB gzipped)", flush=True)
        if "gzip" in self.headers.get("Accept-Encoding", ""):
            body, enc = gz, "gzip"
        else:
            body, enc = gzip.decompress(gz), None
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        if enc:
            self.send_header("Content-Encoding", enc)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def resolve(self, path):
        """Map a URL path to a file, refusing anything outside the allowed folders."""
        if path in ("", "/"):
            path = "/index.html"
        base, rel = WEB, path.lstrip("/")
        for prefix, folder in STATIC.items():
            if path.startswith(prefix):
                base, rel = folder, path[len(prefix):]
                break
        target = (base / rel).resolve()
        try:
            target.relative_to(base.resolve())
        except ValueError:
            return None
        if not target.is_file() or target.suffix == ".py":
            return None
        return target

    def static(self, path):
        from urllib.parse import unquote
        target = self.resolve(unquote(path))
        if target is None:
            self.send_error(404, "Not found")
            return
        size = target.stat().st_size
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):        # Safari needs byte ranges to play the mp4
            a, _, b = rng[6:].split(",")[0].partition("-")
            try:
                if a:
                    start = int(a)
                    end = int(b) if b else size - 1
                else:
                    start = size - int(b)
                end = min(end, size - 1)
            except ValueError:
                start, end = 0, size - 1
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(target, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)


def main():
    global POOL
    ap = argparse.ArgumentParser(description="Drone lifeguard demo")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    POOL = ProcessPoolExecutor(max_workers=4)
    list(POOL.map(demo_data.warmup, range(4)))           # start the workers now
    # run the report's showcase mission in the background so the first click is instant
    threading.Thread(target=run_all, args=((1004, 35.0, 90.0, 6.0, 0.8),), daemon=True).start()

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    base = f"http://localhost:{args.port}"
    print(f"Open {base}   (Ctrl+C to stop)\n"
          f"  live demo     {base}/#demo\n"
          f"  results       {base}/#results", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        httpd.server_close()
        POOL.shutdown(cancel_futures=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
