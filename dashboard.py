"""
dashboard.py

Performance dashboard for the adaptive interview app.

  python dashboard.py            open the dashboard (app-style window)
  python dashboard.py --check    show which CSV columns were matched
  python dashboard.py --no-window   just run the server and print the address

Reads every interview_log_*.csv in this folder, so it keeps working if the log
columns change. Standard library only, so it runs in any of your venvs.
Put dashboard.py and dashboard.html next to interview_app.py.
"""

import os
import re
import sys
import csv
import json
import glob
import time
import shutil
import secrets
import threading
import subprocess
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "dashboard.html")
INTERVIEW_SCRIPT = os.path.join(HERE, "interview_app.py")
IDLE_TIMEOUT = 120  # seconds without the page asking for data before the server stops
TOKEN = secrets.token_hex(16)

# logical field -> (header names to look for, header words to avoid)
FIELDS = {
    "round": (["round"], []),
    "difficulty": (["difficulty"], []),
    "question": (["question_text", "question"], []),
    "transcript": (["transcript"], []),
    "verdict": (["answer_verdict", "verdict"], []),
    "answer_score": (["answer_score", "total_score", "score"],
                     ["confidence", "stress", "correctness", "completeness", "understanding", "clarity"]),
    "correctness": (["correctness"], []),
    "completeness": (["completeness"], []),
    "understanding": (["understanding"], []),
    "clarity": (["clarity"], []),
    "feedback": (["feedback"], []),
    "stress": (["stress_level", "stress"], []),
    "confidence": (["confidence_pct", "behavioral_confidence", "confidence"], []),
}

_last_seen = [None]


def pick(headers, keys, avoid):
    lowered = {h: h.strip().lower() for h in headers}

    def ok(low):
        if low == "id" or low.endswith("_id") or "path" in low:
            return False
        return not any(a in low for a in avoid)

    for k in keys:
        for h, low in lowered.items():
            if low == k:
                return h
    for k in keys:
        for h, low in lowered.items():
            if k in low and ok(low):
                return h
    return None


def num(v):
    if v is None:
        return None
    s = str(v).strip().replace("%", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def norm_stress(v):
    s = (v or "").strip().lower()
    if s.startswith("low"):
        return "Low"
    if s.startswith("med"):
        return "Medium"
    if s.startswith("high"):
        return "High"
    return None


def norm_difficulty(v):
    s = (v or "").strip().lower()
    return s if s in ("easy", "medium", "hard") else None


def session_time(path):
    m = re.search(r"(\d{8})_(\d{6})", os.path.basename(path))
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    return datetime.fromtimestamp(os.path.getmtime(path))


def read_session(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        cols = {name: pick(headers, keys, avoid) for name, (keys, avoid) in FIELDS.items()}
        rows = list(reader)
    rounds = []
    for i, row in enumerate(rows):
        def get(name):
            c = cols[name]
            return (row.get(c) or "").strip() if c else ""
        rnd = num(get("round"))
        rounds.append({
            "round": int(rnd) if rnd is not None else i + 1,
            "difficulty": norm_difficulty(get("difficulty")),
            "question": get("question"),
            "transcript": get("transcript"),
            "verdict": get("verdict").lower().replace(" ", "_") or None,
            "answer_score": num(get("answer_score")),
            "correctness": num(get("correctness")),
            "completeness": num(get("completeness")),
            "understanding": num(get("understanding")),
            "clarity": num(get("clarity")),
            "feedback": get("feedback"),
            "stress": norm_stress(get("stress")),
            "confidence": num(get("confidence")),
        })
    return cols, rounds


def load_sessions():
    paths = sorted(glob.glob(os.path.join(HERE, "interview_log_*.csv")))
    sessions = []
    for p in paths:
        try:
            _, rounds = read_session(p)
        except Exception as e:
            print(f"[dashboard] skipped {os.path.basename(p)}: {e}")
            continue
        if not rounds:
            continue
        ts = session_time(p)
        sessions.append({"id": ts.strftime("%Y%m%d_%H%M%S"), "ts": ts.isoformat(), "rounds": rounds})
    sessions.sort(key=lambda s: s["ts"])
    return sessions


def payload():
    return {"sessions": load_sessions(), "can_start": os.path.exists(INTERVIEW_SCRIPT)}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _host_ok(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost")

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, "{}")
        if self.path in ("/", "/index.html"):
            try:
                with open(TEMPLATE, encoding="utf-8") as f:
                    html = f.read().replace("__TOKEN__", TOKEN)
            except OSError:
                return self._send(500, "dashboard.html not found next to dashboard.py", "text/plain")
            _last_seen[0] = time.time()
            return self._send(200, html, "text/html")
        if self.path.startswith("/api/data"):
            _last_seen[0] = time.time()
            return self._send(200, json.dumps(payload()))
        self._send(404, "{}")

    def do_POST(self):
        if not self._host_ok() or self.headers.get("X-Token") != TOKEN:
            return self._send(403, json.dumps({"ok": False, "error": "Not allowed"}))
        if self.path == "/api/start":
            if not os.path.exists(INTERVIEW_SCRIPT):
                return self._send(200, json.dumps({"ok": False, "error": "interview_app.py not found"}))
            subprocess.Popen([sys.executable, INTERVIEW_SCRIPT], cwd=HERE)
            return self._send(200, json.dumps({"ok": True}))
        self._send(404, "{}")


def open_window(url):
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
            try:
                subprocess.Popen([exe, f"--app={url}", "--window-size=1240,900"])
                return
            except OSError:
                continue
    webbrowser.open(url)


def check():
    paths = sorted(glob.glob(os.path.join(HERE, "interview_log_*.csv")))
    if not paths:
        print("No interview_log_*.csv files found in", HERE)
        return
    for p in paths:
        cols, rounds = read_session(p)
        print(f"\n{os.path.basename(p)}  ({len(rounds)} rounds)")
        for name, col in cols.items():
            print(f"  {name:<14} <- {col if col else '(not found)'}")


def main():
    if "--check" in sys.argv:
        return check()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print("Interview Coach dashboard:", url)

    def watchdog():
        while True:
            time.sleep(5)
            seen = _last_seen[0]
            if seen is not None and time.time() - seen > IDLE_TIMEOUT:
                server.shutdown()
                return

    threading.Thread(target=watchdog, daemon=True).start()
    if "--no-window" not in sys.argv:
        open_window(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
