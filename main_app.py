"""
main_app.py  -  Interview Coach (one app)

    python main_app.py                 open the app
    python main_app.py --no-window     only run the server and print the address
    python main_app.py --port 8765     choose the port (default 8765, falls back if busy)

How it works
  * This file captures the webcam and microphone and runs the whole analysis
    pipeline (Whisper, Ollama, MediaPipe gaze, DeepFace, voice stress).
  * The interface is interview_ui.html, shown in an app-style Edge/Chrome window.
    The live camera preview is streamed to it from here, so the browser never
    needs camera permissions.
  * The Progress tab shows your existing dashboard.html / dashboard.py.

Run it with the SAME venv that has mediapipe, faster-whisper, sounddevice,
pyttsx3, opencv-python, requests installed (your distraction-system venv).

Keep these files together in one folder:
  main_app.py, interview_ui.html, dashboard.py, dashboard.html,
  gaze_analysis.py, answer_evaluator.py, llm_interviewer.py,
  video_analysis.py, question_bank.json
"""

import os
import sys
import csv
import math
import json
import wave
import time
import random
import secrets
import shutil
import threading
import subprocess
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import requests
import sounddevice as sd
import mediapipe as mp
import pyttsx3

import gaze_analysis
import answer_evaluator
from answer_evaluator import transcribe_answer, evaluate_answer
from llm_interviewer import load_question_bank, get_next_question

try:
    import dashboard as dash_mod
except Exception as _exc:  # dashboard is optional
    print(f"[App] dashboard.py could not be imported: {_exc}")
    dash_mod = None


# ---- CONFIG: update these if your folders change ----

DEEPFACE_PYTHON = (
    r"C:\Users\vishnu\Downloads\CLG\Final_year"
    r"\deepface_env\Scripts\python.exe"
)
VOICE_PYTHON = (
    r"C:\Users\vishnu\Downloads\CLG\Final_year"
    r"\voice_project\.venv\Scripts\python.exe"
)
VOICE_SCRIPT = (
    r"C:\Users\vishnu\Downloads\CLG\Final_year"
    r"\voice_project\app\predict_stress.py"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_ANALYSIS_SCRIPT = os.path.join(BASE_DIR, "video_analysis.py")
QUESTION_BANK_PATH = os.path.join(BASE_DIR, "question_bank.json")
UI_PATH = os.path.join(BASE_DIR, "interview_ui.html")
DASHBOARD_HTML = os.path.join(BASE_DIR, "dashboard.html")

AUDIO_DEVICE = 1            # AB13X USB microphone; falls back to the system default
AUDIO_SAMPLE_RATE = 44100
AUDIO_CHANNELS = 1

OLLAMA_BASE = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2"

PREVIEW_MAX_WIDTH = 960
DEFAULT_PORT = 8765
IDLE_TIMEOUT = 90           # seconds with no browser activity before the app exits
TOKEN = secrets.token_hex(16)

STRESS_VAL = {"Low": 100, "Medium": 50, "High": 0}

STEP_NAMES = [
    "Transcribing your speech",
    "Scoring your answer",
    "Checking eye contact",
    "Reading your expression",
    "Measuring voice stress",
    "Choosing your next question",
]

CHECK_LABELS = [
    ("bank", "Question bank"),
    ("mic", "Microphone"),
    ("whisper", "Speech recognition"),
    ("ollama", "Answer scoring (Ollama)"),
    ("deepface", "Expression analysis"),
    ("voice", "Voice-stress analysis"),
]

mp_face_detection = mp.solutions.face_detection


def _no_guide(msg="Looking for you…"):
    return {"ok": False, "msg": msg,
            "checks": {"face": False, "centered": False, "distance": False, "level": False}}


def _guide_from(detections):
    """Turns a face detection into position feedback for the get-ready screen."""
    if not detections:
        return _no_guide("I can't see your face. Move into the frame.")
    d = max(detections, key=lambda x: x.location_data.relative_bounding_box.width)
    bb = d.location_data.relative_bounding_box
    cx = bb.xmin + bb.width / 2
    cy = bb.ymin + bb.height / 2
    w = bb.width
    roll = 0.0
    kp = d.location_data.relative_keypoints
    if len(kp) >= 2:
        a, b = sorted(kp[:2], key=lambda k: k.x)
        roll = math.degrees(math.atan2(b.y - a.y, b.x - a.x))

    horiz_ok = abs(cx - 0.5) < 0.09
    vert_ok = 0.34 < cy < 0.54
    far, near = w < 0.17, w > 0.40
    level_ok = abs(roll) < 7

    if far:
        msg = "Move a little closer to the camera."
    elif near:
        msg = "Move back a little."
    elif cx < 0.41:
        msg = "Shift a little to the right."
    elif cx > 0.59:
        msg = "Shift a little to the left."
    elif cy >= 0.54:
        msg = "Sit up taller, or raise your camera to eye level."
    elif cy <= 0.34:
        msg = "Lower your camera a little, or lean back."
    elif not level_ok:
        msg = "Level your head. Keep your chin straight and slightly up."
    else:
        msg = "Perfect. Sit tall, chin level, shoulders relaxed."

    checks = {"face": True, "centered": horiz_ok and vert_ok,
              "distance": not far and not near, "level": level_ok}
    return {"ok": all(checks.values()), "msg": msg, "checks": checks}


def _num(v):
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


class Engine:
    def __init__(self):
        self.lock = threading.RLock()

        self.screen = "home"            # home | ready | interview | summary
        self.face_guide = _no_guide()
        self.starting = False
        self.speak_enabled = True
        self.speaking = False
        self.speak_deadline = 0.0
        self._tts_lock = threading.Lock()

        self.question_bank = []
        self.asked_ids = set()
        self.round_num = 0
        self.log_rows = []
        self.round_views = []
        self.answer_scores = []
        self.current_question = None
        self.current_difficulty = "medium"
        self.session_timestamp = None

        self.recording = False
        self.processing = False
        self.closing = False
        self.exhausted = False
        self.steps = []
        self.result = None
        self.notice = {"id": 0, "text": "", "kind": "info"}

        # camera
        self.cam_gen = 0
        self.cam_w, self.cam_h, self.cam_fps = 640, 480, 20.0
        self.writer = None
        self.rec_lock = threading.Lock()
        self.latest_frame = None
        self.frame_seq = 0
        self.jpeg = None
        self.jpeg_id = 0
        self.jpeg_cond = threading.Condition()
        self.face_found = False

        # audio
        self.audio_stream = None
        self.audio_frames = []
        self.level = 0.0
        self.output_path = None
        self.audio_path = None
        self.rec_start = None

        # readiness checks
        self.check_results = {}
        self.checks_running = False
        self.whisper_state = "loading"

        # liveness
        self.last_seen = time.time()
        self.bye_at = None
        self.shutdown_flag = False

    # ------------------------------------------------------------------
    # small helpers
    # ------------------------------------------------------------------

    @property
    def in_interview(self):
        return self.screen == "interview"

    @property
    def camera_active(self):
        return self.screen in ("ready", "interview")

    def touch(self):
        self.last_seen = time.time()

    def notify(self, text, kind="error"):
        with self.lock:
            self.notice = {"id": self.notice["id"] + 1, "text": text, "kind": kind}

    def _set_step(self, idx, state):
        with self.lock:
            if 0 <= idx < len(self.steps):
                self.steps[idx]["state"] = state

    # ------------------------------------------------------------------
    # readiness checks + Whisper warm-up
    # ------------------------------------------------------------------

    def warm_up_whisper(self):
        try:
            if answer_evaluator._whisper_model is None:
                from faster_whisper import WhisperModel
                print("[STT] Pre-loading Whisper base model...")
                answer_evaluator._whisper_model = WhisperModel(
                    "base", device="cpu", compute_type="int8"
                )
            self.whisper_state = "ready"
        except Exception as exc:
            print(f"[STT] Warm-up failed: {exc}")
            self.whisper_state = "error"

    def run_checks(self):
        with self.lock:
            if self.checks_running:
                return
            self.checks_running = True
            self.check_results = {}

        def put(key, status, detail=""):
            with self.lock:
                self.check_results[key] = {"status": status, "detail": detail}

        def work():
            try:
                # question bank (required)
                try:
                    bank = load_question_bank(QUESTION_BANK_PATH)
                    put("bank", "ok", f"{len(bank)} questions")
                except FileNotFoundError:
                    put("bank", "bad", "question_bank.json not found next to main_app.py")
                except Exception as exc:
                    put("bank", "bad", str(exc))

                # microphone
                try:
                    dev = sd.query_devices(AUDIO_DEVICE)
                    if dev.get("max_input_channels", 0) > 0:
                        put("mic", "ok", dev.get("name", "Input device"))
                    else:
                        raise ValueError("no input channels")
                except Exception:
                    try:
                        dev = sd.query_devices(kind="input")
                        put("mic", "warn", f"Device {AUDIO_DEVICE} not found. Using {dev.get('name', 'default microphone')}")
                    except Exception:
                        put("mic", "bad", "No microphone found")

                # optional environments
                ok = os.path.exists(DEEPFACE_PYTHON) and os.path.exists(VIDEO_ANALYSIS_SCRIPT)
                put("deepface", "ok" if ok else "warn",
                    "DeepFace environment found" if ok else "Not found. Expression analysis will be skipped")
                ok = os.path.exists(VOICE_PYTHON) and os.path.exists(VOICE_SCRIPT)
                put("voice", "ok" if ok else "warn",
                    "Voice environment found" if ok else "Not found. Voice-stress analysis will be skipped")

                # Ollama
                try:
                    r = requests.get(OLLAMA_BASE + "/api/tags", timeout=2)
                    r.raise_for_status()
                    names = [m.get("name", "") for m in r.json().get("models", [])]
                    if any(n.startswith(OLLAMA_MODEL) for n in names):
                        put("ollama", "ok", f"{OLLAMA_MODEL} is running")
                    else:
                        put("ollama", "warn", f"Running, but {OLLAMA_MODEL} is not installed. Answers won't be scored")
                except Exception:
                    put("ollama", "warn", "Not reachable. Answers won't be scored. Start it with: ollama serve")
            finally:
                with self.lock:
                    self.checks_running = False

        threading.Thread(target=work, daemon=True).start()

    def _checks_view(self):
        out = []
        for key, label in CHECK_LABELS:
            if key == "whisper":
                st = {"loading": ("checking", "Loading the model…"),
                      "ready": ("ok", "Whisper base is loaded"),
                      "error": ("bad", "Could not load faster-whisper")}[self.whisper_state]
                out.append({"key": key, "label": label, "status": st[0], "detail": st[1]})
                continue
            r = self.check_results.get(key)
            if r is None:
                out.append({"key": key, "label": label, "status": "checking", "detail": ""})
            else:
                out.append({"key": key, "label": label, "status": r["status"], "detail": r["detail"]})
        return out

    # ------------------------------------------------------------------
    # text to speech
    # ------------------------------------------------------------------

    def speak(self, text):
        if not self.speak_enabled or not text:
            return

        def run():
            with self._tts_lock:
                self.speaking = True
                self.speak_deadline = time.time() + 25
                try:
                    engine = pyttsx3.init()
                    engine.setProperty("rate", 170)
                    engine.say(text)
                    engine.runAndWait()
                    engine.stop()
                except Exception as exc:
                    print(f"[TTS] Could not speak question: {exc}")
                finally:
                    self.speaking = False

        threading.Thread(target=run, daemon=True).start()

    def set_speak(self, on):
        with self.lock:
            self.speak_enabled = bool(on)

    def replay(self):
        with self.lock:
            q = self.current_question
            if not (self.in_interview and q) or self.recording:
                return
            was = self.speak_enabled
            self.speak_enabled = True
        self.speak(q["text"])
        with self.lock:
            self.speak_enabled = was

    # ------------------------------------------------------------------
    # camera threads
    # ------------------------------------------------------------------

    def _capture_loop(self, cap, gen):
        """Reads the webcam as fast as it delivers frames; writes to disk while recording."""
        try:
            while self.cam_gen == gen:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                frame = cv2.flip(frame, 1)
                with self.rec_lock:
                    if self.recording and self.writer is not None:
                        self.writer.write(frame)
                self.latest_frame = frame
                self.frame_seq += 1
        finally:
            cap.release()

    def _preview_loop(self, gen):
        """Makes JPEG preview frames and a light face-detected flag."""
        detector = None
        try:
            detector = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        except Exception as exc:
            print(f"[Preview] Face detector unavailable: {exc}")
        last_seq, n = -1, 0
        try:
            while self.cam_gen == gen:
                frame, seq = self.latest_frame, self.frame_seq
                if frame is None or seq == last_seq:
                    time.sleep(0.01)
                    continue
                last_seq = seq
                n += 1
                if detector is not None and n % 4 == 0:
                    try:
                        res = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        self.face_found = bool(res.detections)
                        self.face_guide = _guide_from(res.detections)
                    except Exception:
                        pass
                h, w = frame.shape[:2]
                small = frame
                if w > PREVIEW_MAX_WIDTH:
                    scale = PREVIEW_MAX_WIDTH / w
                    small = cv2.resize(frame, (PREVIEW_MAX_WIDTH, int(h * scale)))
                ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with self.jpeg_cond:
                        self.jpeg = buf.tobytes()
                        self.jpeg_id += 1
                        self.jpeg_cond.notify_all()
                time.sleep(0.025)
        finally:
            if detector is not None:
                try:
                    detector.close()
                except Exception:
                    pass

    def _stop_camera(self):
        self.cam_gen += 1
        self.latest_frame = None
        self.face_found = False
        self.face_guide = _no_guide()
        with self.rec_lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
        with self.jpeg_cond:
            self.jpeg_cond.notify_all()

    # ------------------------------------------------------------------
    # interview lifecycle
    # ------------------------------------------------------------------

    def start_interview(self):
        with self.lock:
            if self.screen == "interview" or self.starting:
                return {"ok": True}
            self.starting = True
        try:
            try:
                bank = load_question_bank(QUESTION_BANK_PATH)
            except Exception as exc:
                return {"ok": False, "error": f"Could not load question_bank.json: {exc}"}

            cap = cv2.VideoCapture(0)       # may take a moment on Windows; lock not held
            if not cap.isOpened():
                cap.release()
                return {"ok": False, "error": "Could not open the webcam. Is another app using it?"}

            with self.lock:
                self.cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                self.cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                fps = cap.get(cv2.CAP_PROP_FPS)
                self.cam_fps = fps if fps and fps > 1 else 20.0

                self.question_bank = bank
                self.asked_ids = set()
                self.round_num = 0
                self.log_rows = []
                self.round_views = []
                self.answer_scores = []
                self.recording = False
                self.processing = False
                self.closing = False
                self.exhausted = False
                self.steps = []
                self.result = None
                self.level = 0.0
                self.session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                medium = [q for q in bank if q["difficulty"] == "medium"]
                first = random.choice(medium or bank)
                self.current_question = dict(first)
                self.current_difficulty = first["difficulty"]
                self.asked_ids.add(first["id"])

                self.cam_gen += 1
                gen = self.cam_gen
                self.latest_frame = None
                self.face_guide = _no_guide()
                self.screen = "ready"       # camera preview first; the interview begins on /api/begin

            threading.Thread(target=self._capture_loop, args=(cap, gen), daemon=True).start()
            threading.Thread(target=self._preview_loop, args=(gen,), daemon=True).start()
            return {"ok": True}
        finally:
            with self.lock:
                self.starting = False

    def begin_interview(self):
        with self.lock:
            if self.screen != "ready":
                return {"ok": self.screen == "interview"}
            self.screen = "interview"
            text = self.current_question["text"]
        self.speak(text)
        return {"ok": True}

    def cancel_ready(self):
        with self.lock:
            if self.screen == "ready":
                self._stop_camera()
                self.screen = "home"
        return {"ok": True}

    def go_home(self):
        with self.lock:
            if self.screen in ("summary", "home"):
                self.screen = "home"
        return {"ok": True}

    def end_interview(self):
        with self.lock:
            if self.screen != "interview":
                return {"ok": True}
            if self.processing:
                self.closing = True
                return {"ok": True}
            if self.recording:
                self.closing = True
                self.stop_recording()
                return {"ok": True}
            self._finish_interview_locked()
        return {"ok": True}

    def _finish_interview_locked(self):
        self._stop_camera()
        if self.log_rows:
            self.screen = "summary"
        else:
            self.screen = "home"
            self.notice = {"id": self.notice["id"] + 1,
                           "text": "Interview ended. No rounds were completed, so nothing was saved.",
                           "kind": "info"}

    # ------------------------------------------------------------------
    # recording
    # ------------------------------------------------------------------

    def audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[Audio] {status}")
        self.audio_frames.append(indata.copy())
        try:
            rms = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2)))
            self.level = 0.6 * self.level + 0.4 * min(1.0, rms / 4000.0)
        except Exception:
            pass

    def _open_audio_stream(self):
        last_exc = None
        for device in (AUDIO_DEVICE, None):
            try:
                stream = sd.InputStream(
                    device=device,
                    samplerate=AUDIO_SAMPLE_RATE,
                    channels=AUDIO_CHANNELS,
                    dtype="int16",
                    callback=self.audio_callback,
                )
                stream.start()
                if device is None:
                    print("[Audio] Configured device failed, using the default microphone.")
                return stream
            except Exception as exc:
                last_exc = exc
        raise last_exc

    def toggle_record(self):
        with self.lock:
            if self.screen != "interview" or self.processing or self.closing:
                return {"ok": False}
            if self.recording:
                self.stop_recording()
            else:
                self.start_recording()
        return {"ok": True}

    def start_recording(self):
        if self.exhausted or self.latest_frame is None:
            self.notify("The camera isn't ready yet. Try again in a second.")
            return

        tag = f"{self.session_timestamp}_r{self.round_num + 1}"
        self.output_path = os.path.join(BASE_DIR, f"interview_{tag}.mp4")
        self.audio_path = os.path.join(BASE_DIR, f"interview_{tag}.wav")

        writer = cv2.VideoWriter(
            self.output_path, cv2.VideoWriter_fourcc(*"mp4v"),
            self.cam_fps, (self.cam_w, self.cam_h),
        )
        if not writer.isOpened():
            writer.release()
            self.notify("Could not create the video recording.")
            return

        self.audio_frames = []
        self.level = 0.0
        try:
            self.audio_stream = self._open_audio_stream()
        except Exception as exc:
            writer.release()
            self.audio_stream = None
            self.notify(f"Could not start the microphone: {exc}")
            return

        with self.rec_lock:
            self.writer = writer
        self.recording = True
        self.rec_start = time.time()

    def stop_recording(self):
        if not self.recording:
            return
        self.recording = False
        self.processing = True
        self.steps = [{"name": n, "state": "pending"} for n in STEP_NAMES]
        self.level = 0.0

        with self.rec_lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None

        if self.audio_stream is not None:
            try:
                self.audio_stream.stop()
                self.audio_stream.close()
            except Exception as exc:
                print(f"[Audio] Error closing microphone: {exc}")
            self.audio_stream = None

        try:
            if self.audio_frames:
                data = np.concatenate(self.audio_frames, axis=0)
                with wave.open(self.audio_path, "wb") as wf:
                    wf.setnchannels(AUDIO_CHANNELS)
                    wf.setsampwidth(2)
                    wf.setframerate(AUDIO_SAMPLE_RATE)
                    wf.writeframes(data.tobytes())
            else:
                self.audio_path = None
        except Exception as exc:
            print(f"[Audio] Could not save WAV: {exc}")
            self.audio_path = None

        threading.Thread(
            target=self.process_round,
            args=(dict(self.current_question), self.current_difficulty,
                  self.round_num + 1, self.output_path, self.audio_path),
            daemon=True,
        ).start()

    # ------------------------------------------------------------------
    # analysis pipeline (background thread)
    # ------------------------------------------------------------------

    def process_round(self, question, difficulty, round_number, video_path, audio_path):
        print(f"\n{'=' * 60}\nROUND {round_number} - {question['text']}\n{'=' * 60}")

        # 0. Transcribe
        self._set_step(0, "active")
        transcript = ""
        if audio_path and os.path.exists(audio_path):
            try:
                transcript = transcribe_answer(audio_path)
            except Exception as exc:
                print(f"[STT] Transcription failed: {exc}")
        self._set_step(0, "done")

        # 1. Evaluate
        self._set_step(1, "active")
        reference_answer = (
            question.get("reference_answer")
            or question.get("expected_answer")
            or question.get("answer")
            or ""
        )
        evaluation = evaluate_answer(
            question=question["text"],
            transcript=transcript,
            reference_answer=reference_answer,
        )
        self._set_step(1, "done")

        # 2. Gaze
        self._set_step(2, "active")
        steady_pct = None
        if video_path and os.path.exists(video_path):
            try:
                gaze_results = gaze_analysis.analyze_video(video_path)
                detected = [r for r in gaze_results if r.get("face_found")]
                if detected:
                    steady_pct = 100 * sum(1 for r in detected if r["steady"]) / len(detected)
            except Exception as exc:
                print(f"[Gaze] Analysis failed: {exc}")
        self._set_step(2, "done")

        # 3. Emotion (DeepFace environment)
        emotion_confidence = None
        if (video_path and os.path.exists(video_path)
                and os.path.exists(DEEPFACE_PYTHON) and os.path.exists(VIDEO_ANALYSIS_SCRIPT)):
            self._set_step(3, "active")
            try:
                proc = subprocess.run(
                    [DEEPFACE_PYTHON, VIDEO_ANALYSIS_SCRIPT, video_path],
                    capture_output=True, text=True, timeout=600,
                )
                print(proc.stdout)
                if proc.returncode != 0:
                    print(f"[Emotion] Error output: {proc.stderr}")
                for line in proc.stdout.splitlines():
                    if "confidence proxy" in line.lower():
                        try:
                            emotion_confidence = float(line.split(":")[-1].strip().replace("%", ""))
                        except ValueError:
                            pass
            except Exception as exc:
                print(f"[Emotion] Analysis failed: {exc}")
            self._set_step(3, "done")
        else:
            self._set_step(3, "skipped")

        # 4. Voice stress (voice environment)
        stress_level = "Unknown"
        if (audio_path and os.path.exists(audio_path)
                and os.path.exists(VOICE_PYTHON) and os.path.exists(VOICE_SCRIPT)):
            self._set_step(4, "active")
            try:
                proc = subprocess.run(
                    [VOICE_PYTHON, VOICE_SCRIPT, audio_path],
                    capture_output=True, text=True, timeout=120,
                )
                print(proc.stdout)
                if proc.returncode != 0:
                    print(f"[Stress] Error output: {proc.stderr}")
                for line in proc.stdout.splitlines():
                    if "predicted stress level" in line.lower():
                        stress_level = line.split(":")[-1].strip()
            except Exception as exc:
                print(f"[Stress] Analysis failed: {exc}")
            self._set_step(4, "done")
        else:
            self._set_step(4, "skipped")

        # Behavioural confidence proxy
        values = [v for v in (steady_pct, emotion_confidence) if v is not None]
        confidence_pct = round(sum(values) / len(values), 1) if values else None

        print(f"\n--- Round {round_number} results ---")
        print(f"Transcript: {transcript}")
        print(f"Answer verdict: {evaluation.get('verdict')}")
        print(f"Answer score: {evaluation.get('total_score')}")
        print(f"Stress: {stress_level}")
        print(f"Behavioral confidence proxy: {confidence_pct}")

        # Log (same columns as before, so dashboard.py keeps working)
        row = {
            "round": round_number,
            "question_id": question["id"],
            "difficulty": difficulty,
            "question_text": question["text"],
            "answer_transcript": transcript,
            "answer_verdict": evaluation.get("verdict"),
            "correctness": evaluation.get("correctness"),
            "completeness": evaluation.get("completeness"),
            "understanding": evaluation.get("understanding"),
            "clarity": evaluation.get("clarity"),
            "answer_score": evaluation.get("total_score"),
            "answer_feedback": evaluation.get("feedback"),
            "strengths": json.dumps(evaluation.get("strengths", []), ensure_ascii=False),
            "missing_points": json.dumps(evaluation.get("missing_points", []), ensure_ascii=False),
            "evaluation_error": evaluation.get("evaluation_error"),
            "stress_level": stress_level,
            "gaze_steady_pct": round(steady_pct, 1) if steady_pct is not None else None,
            "emotion_confidence_proxy": emotion_confidence,
            "confidence_pct": confidence_pct,
            "video_path": video_path,
            "audio_path": audio_path,
        }
        view = {
            "round": round_number,
            "difficulty": difficulty,
            "question": question["text"],
            "transcript": transcript,
            "verdict": evaluation.get("verdict"),
            "score": _num(evaluation.get("total_score")),
            "correctness": _num(evaluation.get("correctness")),
            "completeness": _num(evaluation.get("completeness")),
            "understanding": _num(evaluation.get("understanding")),
            "clarity": _num(evaluation.get("clarity")),
            "feedback": evaluation.get("feedback") or "",
            "strengths": [str(s) for s in (evaluation.get("strengths") or [])][:4],
            "missing": [str(s) for s in (evaluation.get("missing_points") or [])][:4],
            "stress": stress_level,
            "confidence": confidence_pct,
            "gaze": round(steady_pct, 1) if steady_pct is not None else None,
            "emotion": emotion_confidence,
            "error": evaluation.get("evaluation_error"),
        }

        with self.lock:
            self.log_rows.append(row)
            self.round_views.append(view)
            self._write_log()
            self.round_num += 1
            previous_scores = self.answer_scores.copy()
            if isinstance(evaluation.get("total_score"), (int, float)):
                self.answer_scores.append(evaluation["total_score"])
            closing = self.closing

        # Choose the next question (skipped if the user already ended)
        next_question = None
        if not closing:
            self._set_step(5, "active")
            next_question = get_next_question(
                question_bank=self.question_bank,
                asked_ids=self.asked_ids,
                stress_level=stress_level,
                confidence_pct=confidence_pct,
                current_difficulty=difficulty,
                answer_evaluation=evaluation,
                recent_scores=previous_scores,
            )
            self._set_step(5, "done")
        else:
            self._set_step(5, "skipped")

        self._finish_round(next_question, view)

    def _finish_round(self, next_question, view):
        with self.lock:
            self.processing = False
            self.result = view

            if self.closing:
                self._finish_interview_locked()
                return

            if next_question is None:
                self.exhausted = True
                return

            qid = next_question["question_id"]
            bank_question = next(q for q in self.question_bank if q["id"] == qid)
            self.current_question = dict(bank_question)
            self.current_question["text"] = next_question["question_text"]
            self.current_difficulty = bank_question["difficulty"]
            self.asked_ids.add(qid)
            text = self.current_question["text"]

        print(f"[LLM] Next question ({self.current_difficulty}): {text}")
        print(f"[LLM] Reasoning: {next_question.get('reasoning', 'n/a')}")
        self.speak(text)

    def _write_log(self):
        if not self.log_rows:
            return
        log_path = os.path.join(BASE_DIR, f"interview_log_{self.session_timestamp}.csv")
        with open(log_path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.log_rows[0].keys()), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.log_rows)
        print(f"[Log] Saved: {log_path}")

    # ------------------------------------------------------------------
    # state for the UI
    # ------------------------------------------------------------------

    def _summary(self):
        rows = self.round_views
        scores = [r["score"] for r in rows if r["score"] is not None]
        confs = [r["confidence"] for r in rows if r["confidence"] is not None]
        comps = [STRESS_VAL[r["stress"]] for r in rows if r["stress"] in STRESS_VAL]
        avg = lambda a: round(sum(a) / len(a), 1) if a else None
        try:
            date = datetime.strptime(self.session_timestamp, "%Y%m%d_%H%M%S").strftime("%d %b %Y, %H:%M")
        except Exception:
            date = ""
        return {
            "date": date,
            "n": len(rows),
            "avg_score": avg(scores),
            "avg_confidence": avg(confs),
            "avg_composure": avg(comps),
            "rows": rows,
            "log_name": f"interview_log_{self.session_timestamp}.csv",
        }

    def state(self):
        with self.lock:
            now = time.time()
            s = {
                "screen": self.screen,
                "can_start": os.path.exists(QUESTION_BANK_PATH),
                "starting": self.starting,
                "checks": self._checks_view(),
                "speak": self.speak_enabled,
                "speaking": bool(self.speaking and now < self.speak_deadline),
                "notice": self.notice,
            }
            if self.screen == "ready":
                s.update({"face": self.face_found, "guide": self.face_guide})
            if self.screen == "interview":
                q = self.current_question or {"text": "", "difficulty": "medium"}
                s.update({
                    "q": {"text": q["text"], "difficulty": self.current_difficulty, "round": self.round_num + 1},
                    "recording": self.recording,
                    "processing": self.processing,
                    "closing": self.closing,
                    "exhausted": self.exhausted,
                    "rec_secs": int(now - self.rec_start) if (self.recording and self.rec_start) else 0,
                    "level": round(self.level, 3),
                    "face": self.face_found,
                    "steps": self.steps,
                    "result": self.result,
                    "rounds_done": len(self.log_rows),
                })
            if self.screen == "summary":
                s["summary"] = self._summary()
            return s

    # ------------------------------------------------------------------
    # shutdown
    # ------------------------------------------------------------------

    def cleanup(self):
        self.shutdown_flag = True
        with self.lock:
            self.recording = False
            if self.audio_stream is not None:
                try:
                    self.audio_stream.stop()
                    self.audio_stream.close()
                except Exception:
                    pass
                self.audio_stream = None
            self._stop_camera()


ENGINE = Engine()


# ----------------------------------------------------------------------
# HTTP server
# ----------------------------------------------------------------------

EMBED_INJECT = """
<style>
.brand,#themeBtn,#refreshBtn,#startBtn{display:none!important}
.nav{position:static!important;border-bottom:0!important;background:transparent!important;backdrop-filter:none!important;-webkit-backdrop-filter:none!important}
.nav-in{justify-content:flex-end!important;padding:12px 28px 0!important}
main{padding-top:14px!important}
</style>
<script>
window.addEventListener('message',function(e){var d=e.data||{};if(d.theme){setTheme(d.theme);render();}});
startInterview=function(){parent.postMessage({start:true},'*');};
</script>
"""


def dashboard_payload():
    if dash_mod is None:
        return {"sessions": [], "can_start": True}
    try:
        p = dash_mod.payload()
        p["can_start"] = True
        return p
    except Exception as exc:
        print(f"[App] Dashboard data failed: {exc}")
        return {"sessions": [], "can_start": True}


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

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, default=str))

    def _read_html(self, path):
        with open(path, encoding="utf-8") as f:
            return f.read().replace("__TOKEN__", TOKEN)

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, "{}")
        ENGINE.touch()
        ENGINE.bye_at = None
        path = self.path.split("?")[0]

        if path in ("/", "/index.html"):
            try:
                return self._send(200, self._read_html(UI_PATH), "text/html")
            except OSError:
                return self._send(500, "interview_ui.html not found next to main_app.py", "text/plain")

        if path == "/dashboard":
            try:
                html = self._read_html(DASHBOARD_HTML)
            except OSError:
                return self._send(
                    200,
                    "<body style='font-family:system-ui;padding:40px;color:#888'>dashboard.html was not found next to main_app.py.</body>",
                    "text/html",
                )
            idx = html.lower().rfind("</body>")
            html = html[:idx] + EMBED_INJECT + html[idx:] if idx != -1 else html + EMBED_INJECT
            return self._send(200, html, "text/html")

        if path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if path == "/api/state":
            return self._json(ENGINE.state())

        if path == "/api/data":
            return self._json(dashboard_payload())

        if path == "/video":
            return self._stream_video()

        self._send(404, "{}")

    def _stream_video(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        last = -1
        try:
            while ENGINE.camera_active and not ENGINE.shutdown_flag:
                with ENGINE.jpeg_cond:
                    ENGINE.jpeg_cond.wait_for(
                        lambda: ENGINE.jpeg_id != last or not ENGINE.camera_active or ENGINE.shutdown_flag,
                        timeout=1.0,
                    )
                    data, cur = ENGINE.jpeg, ENGINE.jpeg_id
                if data is None or cur == last:
                    continue
                last = cur
                ENGINE.touch()
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(data)).encode() + b"\r\n\r\n"
                )
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def do_POST(self):
        if not self._host_ok():
            return self._send(403, "{}")
        path = self.path.split("?")[0]

        if path == "/api/bye":      # sendBeacon from the closing window (no custom headers possible)
            ENGINE.bye_at = time.time()
            return self._json({"ok": True})

        if self.headers.get("X-Token") != TOKEN:
            return self._json({"ok": False, "error": "Not allowed"}, 403)

        ENGINE.touch()
        ENGINE.bye_at = None
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        except Exception:
            body = {}

        try:
            if path == "/api/start":
                return self._json(ENGINE.start_interview())
            if path == "/api/begin":
                return self._json(ENGINE.begin_interview())
            if path == "/api/cancel":
                return self._json(ENGINE.cancel_ready())
            if path == "/api/record":
                return self._json(ENGINE.toggle_record())
            if path == "/api/end":
                return self._json(ENGINE.end_interview())
            if path == "/api/home":
                return self._json(ENGINE.go_home())
            if path == "/api/speak":
                ENGINE.set_speak(body.get("on", True))
                return self._json({"ok": True})
            if path == "/api/replay":
                ENGINE.replay()
                return self._json({"ok": True})
            if path == "/api/recheck":
                ENGINE.run_checks()
                return self._json({"ok": True})
        except Exception as exc:
            print(f"[App] Request {path} failed: {exc}")
            return self._json({"ok": False, "error": str(exc)})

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
                subprocess.Popen([exe, f"--app={url}", "--window-size=1280,900"])
                return
            except OSError:
                continue
    webbrowser.open(url)


def make_server(port):
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def main():
    port = DEFAULT_PORT
    if "--port" in sys.argv:
        try:
            port = int(sys.argv[sys.argv.index("--port") + 1])
        except (ValueError, IndexError):
            pass

    server = make_server(port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print("Interview Coach:", url)

    ENGINE.run_checks()
    threading.Thread(target=ENGINE.warm_up_whisper, daemon=True).start()

    def watchdog():
        while True:
            time.sleep(2)
            if ENGINE.processing:           # never quit mid-analysis
                continue
            now = time.time()
            closed = ENGINE.bye_at is not None and now - ENGINE.bye_at > 4
            idle = now - ENGINE.last_seen > IDLE_TIMEOUT
            if closed or idle:
                print("[App] Window closed. Shutting down.")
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
        ENGINE.cleanup()
        server.server_close()


if __name__ == "__main__":
    main()
