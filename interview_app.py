
"""
interview_app.py

Adaptive interview application.

Features:
- Webcam and microphone recording.
- Gaze analysis using MediaPipe.
- Emotion analysis using your existing DeepFace environment.
- Voice stress analysis using your existing voice_project environment.
- Local speech-to-text using faster-whisper.
- Local answer evaluation using Ollama / Llama 3.2.
- Adaptive difficulty based on answer scores.
- CSV logs containing transcripts, scores, and feedback.

No Gemini API key is required.
"""

import os
import csv
import json
import wave
import random
import threading
import subprocess
from datetime import datetime

import cv2
import numpy as np
import sounddevice as sd
import mediapipe as mp
import tkinter as tk
from PIL import Image, ImageTk
import pyttsx3

import gaze_analysis
from answer_evaluator import transcribe_answer, evaluate_answer
from llm_interviewer import load_question_bank, get_next_question


# ---- CONFIG: update these paths if your folders change ----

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

AUDIO_SAMPLE_RATE = 44100
AUDIO_CHANNELS = 1


mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh


class InterviewApp:
    def __init__(self, root):
        self.root = root
        root.title("Adaptive Interview Session")
        root.geometry("850x750")

        self.question_bank = load_question_bank(QUESTION_BANK_PATH)
        self.asked_ids = set()
        self.round_num = 0
        self.log_rows = []
        self.answer_scores = []

        self.session_timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        # Select the initial medium-difficulty question if possible.
        medium_questions = [
            q for q in self.question_bank
            if q["difficulty"] == "medium"
        ]

        first_pool = medium_questions or self.question_bank
        first_question = random.choice(first_pool)

        self.current_question = first_question
        self.current_difficulty = first_question["difficulty"]
        self.asked_ids.add(first_question["id"])

        # Recording state.
        self.recording = False
        self.processing = False
        self.closing_requested = False

        self.cap = None
        self.writer = None
        self.output_path = None
        self.audio_path = None
        self.audio_frames = []
        self.audio_stream = None

        # ---- GUI ----

        self.question_label = tk.Label(
            root,
            text=self.current_question["text"],
            font=("Arial", 14, "bold"),
            wraplength=780,
            justify="left",
        )
        self.question_label.pack(pady=15, padx=15)

        self.video_label = tk.Label(root)
        self.video_label.pack(padx=10, pady=5)

        self.status_label = tk.Label(
            root,
            text="Idle — press Start Answer when ready",
            font=("Arial", 12),
            wraplength=780,
        )
        self.status_label.pack(pady=8)

        button_frame = tk.Frame(root)
        button_frame.pack(pady=12)

        self.toggle_btn = tk.Button(
            button_frame,
            text="Start Answer",
            command=self.toggle_recording,
            width=18,
            height=2,
            font=("Arial", 11),
        )
        self.toggle_btn.grid(row=0, column=0, padx=6)

        self.end_btn = tk.Button(
            button_frame,
            text="End Interview",
            command=self.end_interview,
            width=18,
            height=2,
            font=("Arial", 11),
        )
        self.end_btn.grid(row=0, column=1, padx=6)

        self.face_mesh = mp_face_mesh.FaceMesh(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            refine_landmarks=True,
        )

        self.drawing_spec = mp_drawing.DrawingSpec(
            thickness=1,
            circle_radius=1,
        )

        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty("rate", 170)

        self.root.protocol("WM_DELETE_WINDOW", self.end_interview)

        self.update_frame()
        self.speak_question(self.current_question["text"])

    # ---- GUI helpers ----

    def set_status(self, message):
        """Schedule GUI changes on Tkinter's main thread."""
        self.root.after(
            0,
            lambda: self.status_label.config(text=message),
        )

    def speak_question(self, text):
        """Speak a question using local text-to-speech."""

        def speak():
            try:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            except Exception as exc:
                print(f"[TTS] Could not speak question: {exc}")

        threading.Thread(target=speak, daemon=True).start()

    # ---- Recording controls ----

    def toggle_recording(self):
        if self.processing:
            return

        if not self.recording:
            self.start_recording()
        else:
            self.stop_recording()

    def audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[Audio] {status}")

        self.audio_frames.append(indata.copy())

    def start_recording(self):
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.cap = None
            self.status_label.config(
                text="ERROR: Could not open webcam."
            )
            return

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1:
            fps = 20.0

        tag = f"{self.session_timestamp}_r{self.round_num + 1}"

        self.output_path = os.path.join(
            BASE_DIR,
            f"interview_{tag}.mp4",
        )

        self.audio_path = os.path.join(
            BASE_DIR,
            f"interview_{tag}.wav",
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(
            self.output_path,
            fourcc,
            fps,
            (width, height),
        )

        if not self.writer.isOpened():
            print("[Video] Warning: could not initialize video writer.")
            self.writer.release()
            self.writer = None
            self.cap.release()
            self.cap = None
            self.status_label.config(
                text="ERROR: Could not create the video recording."
            )
            return

        self.audio_frames = []

  
        try:
            self.audio_stream = sd.InputStream(
                device=1,  # Use AB13X USB microphone
                samplerate=AUDIO_SAMPLE_RATE,
                channels=AUDIO_CHANNELS,
                dtype="int16",
                callback=self.audio_callback,
            )
            self.audio_stream.start()


        except Exception as exc:
            print(f"[Audio] Could not start microphone: {exc}")

            self.writer.release()
            self.writer = None
            self.cap.release()
            self.cap = None
            self.audio_stream = None

            self.status_label.config(
                text=f"ERROR: Could not start microphone: {exc}"
            )
            return

        self.recording = True
        self.toggle_btn.config(text="Stop Answer")
        self.status_label.config(text="Recording your answer...")

    def stop_recording(self):
        if not self.recording:
            return

        self.recording = False
        self.processing = True

        self.toggle_btn.config(
            text="Processing...",
            state="disabled",
        )
        self.status_label.config(
            text="Analyzing speech, video, and answer..."
        )

        # Release video resources.
        if self.writer is not None:
            self.writer.release()
            self.writer = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        # Stop the microphone.
        if self.audio_stream is not None:
            try:
                self.audio_stream.stop()
                self.audio_stream.close()
            except Exception as exc:
                print(f"[Audio] Error closing microphone: {exc}")

            self.audio_stream = None

        # Save the recorded audio.
        try:
            if self.audio_frames:
                audio_data = np.concatenate(
                    self.audio_frames,
                    axis=0,
                )

                with wave.open(self.audio_path, "wb") as wav_file:
                    wav_file.setnchannels(AUDIO_CHANNELS)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(AUDIO_SAMPLE_RATE)
                    wav_file.writeframes(audio_data.tobytes())
            else:
                self.audio_path = None

        except Exception as exc:
            print(f"[Audio] Could not save WAV: {exc}")
            self.audio_path = None

        threading.Thread(
            target=self.process_round,
            daemon=True,
        ).start()

    def update_frame(self):
        """Update the webcam preview while recording."""

        if self.recording and self.cap is not None:
            success, frame = self.cap.read()

            if success:
                frame = cv2.flip(frame, 1)

                if self.writer is not None:
                    self.writer.write(frame)

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                results = self.face_mesh.process(rgb)
                display = frame.copy()

                if results.multi_face_landmarks:
                    for landmarks in results.multi_face_landmarks:
                        mp_drawing.draw_landmarks(
                            image=display,
                            landmark_list=landmarks,
                            landmark_drawing_spec=self.drawing_spec,
                            connection_drawing_spec=self.drawing_spec,
                        )

                display_rgb = cv2.cvtColor(
                    display,
                    cv2.COLOR_BGR2RGB,
                )

                image = Image.fromarray(display_rgb)
                image_tk = ImageTk.PhotoImage(image=image)

                self.video_label.imgtk = image_tk
                self.video_label.config(image=image_tk)

        self.root.after(15, self.update_frame)

    # ---- Post-round processing ----

    def process_round(self):
        """Run analyses and evaluate the candidate's spoken answer."""

        video_path = self.output_path
        audio_path = self.audio_path

        # Capture the question for this round before processing starts.
        question = dict(self.current_question)
        difficulty = self.current_difficulty
        round_number = self.round_num + 1

        print(
            f"\n{'=' * 60}\n"
            f"ROUND {round_number} — {question['text']}\n"
            f"{'=' * 60}"
        )

        # 1. Transcribe the spoken answer.
        transcript = ""

        if audio_path and os.path.exists(audio_path):
            try:
                transcript = transcribe_answer(audio_path)
            except Exception as exc:
                print(f"[STT] Transcription failed: {exc}")

        # 2. Evaluate the answer with Ollama.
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

        # 3. Analyze gaze.
        steady_pct = None

        if video_path and os.path.exists(video_path):
            try:
                gaze_results = gaze_analysis.analyze_video(
                    video_path
                )

                detected = [
                    item for item in gaze_results
                    if item.get("face_found")
                ]

                if detected:
                    steady_pct = (
                        100
                        * sum(
                            1 for item in detected
                            if item["steady"]
                        )
                        / len(detected)
                    )

            except Exception as exc:
                print(f"[Gaze] Analysis failed: {exc}")

        # 4. Analyze facial emotion using the existing environment.
        emotion_confidence = None

        if (
            video_path
            and os.path.exists(video_path)
            and os.path.exists(DEEPFACE_PYTHON)
            and os.path.exists(VIDEO_ANALYSIS_SCRIPT)
        ):
            try:
                proc = subprocess.run(
                    [
                        DEEPFACE_PYTHON,
                        VIDEO_ANALYSIS_SCRIPT,
                        video_path,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=600,
                )

                print(proc.stdout)

                if proc.returncode != 0:
                    print(f"[Emotion] Error output: {proc.stderr}")

                for line in proc.stdout.splitlines():
                    if "confidence proxy" in line.lower():
                        try:
                            emotion_confidence = float(
                                line.split(":")[-1]
                                .strip()
                                .replace("%", "")
                            )
                        except ValueError:
                            pass

            except Exception as exc:
                print(f"[Emotion] Analysis failed: {exc}")

        # 5. Analyze voice stress using the existing environment.
        stress_level = "Unknown"

        if (
            audio_path
            and os.path.exists(audio_path)
            and os.path.exists(VOICE_PYTHON)
            and os.path.exists(VOICE_SCRIPT)
        ):
            try:
                proc = subprocess.run(
                    [
                        VOICE_PYTHON,
                        VOICE_SCRIPT,
                        audio_path,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )

                print(proc.stdout)

                if proc.returncode != 0:
                    print(f"[Stress] Error output: {proc.stderr}")

                for line in proc.stdout.splitlines():
                    if "predicted stress level" in line.lower():
                        stress_level = line.split(":")[-1].strip()

            except Exception as exc:
                print(f"[Stress] Analysis failed: {exc}")

        # 6. Calculate the behavioral confidence proxy.
        values = [
            value for value in (steady_pct, emotion_confidence)
            if value is not None
        ]

        confidence_pct = (
            round(sum(values) / len(values), 1)
            if values
            else None
        )

        print(f"\n--- Round {round_number} results ---")
        print(f"Transcript: {transcript}")
        print(f"Answer verdict: {evaluation.get('verdict')}")
        print(f"Answer score: {evaluation.get('total_score')}")
        print(f"Stress: {stress_level}")
        print(f"Behavioral confidence proxy: {confidence_pct}")

        # 7. Log all results.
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
            "strengths": json.dumps(
                evaluation.get("strengths", []),
                ensure_ascii=False,
            ),
            "missing_points": json.dumps(
                evaluation.get("missing_points", []),
                ensure_ascii=False,
            ),
            "evaluation_error": evaluation.get("evaluation_error"),
            "stress_level": stress_level,
            "gaze_steady_pct": (
                round(steady_pct, 1)
                if steady_pct is not None
                else None
            ),
            "emotion_confidence_proxy": emotion_confidence,
            "confidence_pct": confidence_pct,
            "video_path": video_path,
            "audio_path": audio_path,
        }

        self.log_rows.append(row)
        self._write_log()

        self.round_num += 1

        # Save the current score for future adaptation.
        score = evaluation.get("total_score")

        if isinstance(score, (int, float)):
            previous_scores = self.answer_scores.copy()
            self.answer_scores.append(score)
        else:
            previous_scores = self.answer_scores.copy()

        # 8. Select the next question using local Ollama.
        next_question = get_next_question(
            question_bank=self.question_bank,
            asked_ids=self.asked_ids,
            stress_level=stress_level,
            confidence_pct=confidence_pct,
            current_difficulty=difficulty,
            answer_evaluation=evaluation,
            recent_scores=previous_scores,
        )

        # Schedule UI changes on Tkinter's main thread.
        self.root.after(
            0,
            lambda: self.finish_round_ui(next_question),
        )

    def finish_round_ui(self, next_question):
        """Update the interface after background analysis is complete."""

        self.processing = False

        if self.closing_requested:
            self.show_summary()
            return

        if next_question is None:
            self.question_label.config(
                text=(
                    "Question bank exhausted. "
                    "Press End Interview to see your summary."
                )
            )
            self.status_label.config(text="All questions completed.")
            self.toggle_btn.config(
                text="Start Answer",
                state="disabled",
            )
            self.end_btn.config(text="End Interview")
            return

        question_id = next_question["question_id"]

        # Keep the complete question-bank record, including any reference
        # answer fields. Use the selected wording if Ollama rephrased it.
        bank_question = next(
            q for q in self.question_bank
            if q["id"] == question_id
        )

        self.current_question = dict(bank_question)
        self.current_question["text"] = next_question["question_text"]
        self.current_difficulty = bank_question["difficulty"]

        self.asked_ids.add(question_id)

        print(
            f"[LLM] Next question ({self.current_difficulty}): "
            f"{self.current_question['text']}"
        )
        print(
            f"[LLM] Reasoning: "
            f"{next_question.get('reasoning', 'n/a')}"
        )

        self.question_label.config(
            text=(
                f"[{self.current_difficulty.upper()}] "
                f"{self.current_question['text']}"
            )
        )

        self.status_label.config(
            text="Ready for your next answer."
        )

        self.toggle_btn.config(
            text="Start Answer",
            state="normal",
        )

        self.speak_question(self.current_question["text"])

    # ---- CSV logging ----

    def _write_log(self):
        if not self.log_rows:
            return

        log_path = os.path.join(
            BASE_DIR,
            f"interview_log_{self.session_timestamp}.csv",
        )

        fieldnames = list(self.log_rows[0].keys())

        with open(
            log_path,
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()
            writer.writerows(self.log_rows)

        print(f"[Log] Saved: {log_path}")

    # ---- Session summary ----

    def end_interview(self):
        """Request the interview to finish without interrupting processing."""

        if self.processing:
            self.closing_requested = True
            self.end_btn.config(state="disabled")
            self.status_label.config(
                text="Finishing current analysis before closing..."
            )
            return

        if self.recording:
            self.closing_requested = True
            self.stop_recording()
            return

        self.show_summary()

    def show_summary(self):
        print("\n" + "=" * 60)
        print("INTERVIEW SESSION SUMMARY")
        print("=" * 60)

        if not self.log_rows:
            print("No completed interview rounds.")
        else:
            for row in self.log_rows:
                print(
                    f"Round {row['round']} [{row['difficulty']}] "
                    f"Score: {row['answer_score']} "
                    f"Verdict: {row['answer_verdict']} "
                    f"Stress: {row['stress_level']} "
                    f"Question: {row['question_text']}"
                )

            scores = [
                row["answer_score"]
                for row in self.log_rows
                if isinstance(row["answer_score"], (int, float))
            ]

            confidences = [
                row["confidence_pct"]
                for row in self.log_rows
                if isinstance(row["confidence_pct"], (int, float))
            ]

            if scores:
                print(
                    f"\nAverage answer score: "
                    f"{round(sum(scores) / len(scores), 1)}/100"
                )

            if confidences:
                print(
                    f"Average behavioral confidence proxy: "
                    f"{round(sum(confidences) / len(confidences), 1)}%"
                )

            print(
                f"\nFull CSV log: "
                f"interview_log_{self.session_timestamp}.csv"
            )

        print("=" * 60 + "\n")

        try:
            self.face_mesh.close()
        except Exception:
            pass

        try:
            self.tts_engine.stop()
        except Exception:
            pass

        self.root.quit()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = InterviewApp(root)
    root.mainloop()
