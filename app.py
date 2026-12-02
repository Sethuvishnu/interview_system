"""
app.py

Combined interface for the Final Year project.

Run this with the SAME Python/venv that has mediapipe==0.10.14 working
(the distraction-system venv) — NOT deepface_env, NOT voice_project's venv.

Flow:
  1. Press "Start Recording" -> webcam opens, live distraction detection
     runs (beeps on Looking Left/Right), the raw video is saved to disk,
     AND the microphone starts recording in parallel to a .wav file.
  2. Press "Stop Recording" -> both video and audio recordings stop, and
     post-processing runs automatically in the background:
       a) gaze_analysis.py's analyze_video() is called directly (same env)
       b) video_analysis.py (DeepFace emotion analysis) is run as a
          subprocess using deepface_env's python.exe
       c) predict_stress.py (voice stress analysis) is run as a subprocess
          using voice_project's python.exe, on the recorded audio
  3. Results print to the terminal: gaze steadiness %, emotion breakdown,
     voice stress level, and a combined confidence score.

IMPORTANT: update DEEPFACE_PYTHON, VOICE_PYTHON, and VOICE_SCRIPT below
to match your actual paths.
"""

import os
import sys
import time
import wave
import threading
import subprocess
from datetime import datetime

import cv2
import numpy as np
import sounddevice as sd
import winsound
import mediapipe as mp
import tkinter as tk
from PIL import Image, ImageTk

import gaze_analysis  # gaze_analysis.py must be in the same folder

# ---- CONFIG: update these paths to match your machine ----
DEEPFACE_PYTHON = r"C:\Users\vishnu\Downloads\CLG\Final_year\deepface_env\Scripts\python.exe"
VIDEO_ANALYSIS_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video_analysis.py")

VOICE_PYTHON = r"C:\Users\vishnu\Downloads\CLG\Final_year\voice_project\.venv\Scripts\python.exe"
VOICE_SCRIPT = r"C:\Users\vishnu\Downloads\CLG\Final_year\voice_project\app\predict_stress.py"

AUDIO_SAMPLE_RATE = 44100
AUDIO_CHANNELS = 1

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh
mp_face_detection = mp.solutions.face_detection

RIGHT_IRIS, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 468, 159, 145
LEFT_IRIS, LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 473, 386, 374


class App:
    def __init__(self, root):
        self.root = root
        root.title("Distraction, Expression & Stress Analyzer")

        self.video_label = tk.Label(root)
        self.video_label.pack()

        self.status_label = tk.Label(root, text="Idle — press Start to begin", font=("Arial", 13))
        self.status_label.pack(pady=6)

        self.toggle_btn = tk.Button(root, text="Start Recording", command=self.toggle_recording,
                                     width=22, height=2, font=("Arial", 11))
        self.toggle_btn.pack(pady=10)

        self.recording = False
        self.cap = None
        self.writer = None
        self.output_path = None
        self.audio_path = None

        # audio recording state
        self.audio_frames = []
        self.audio_stream = None

        self.face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5,
                                                min_tracking_confidence=0.5,
                                                refine_landmarks=True)
        self.face_detection = mp_face_detection.FaceDetection(model_selection=0,
                                                                min_detection_confidence=0.5)
        self.drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

        self.update_frame()

    def toggle_recording(self):
        if not self.recording:
            self.start_recording()
        else:
            self.stop_recording()

    # ---- Audio ----
    def audio_callback(self, indata, frames, time_info, status):
        self.audio_frames.append(indata.copy())

    def start_audio(self, timestamp):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.audio_path = os.path.join(
            base_dir, f"session_{timestamp}.wav"
        )
        self.audio_frames = []

        try:
            self.audio_stream = sd.InputStream(
                device=1,  # AB13X USB microphone
                samplerate=AUDIO_SAMPLE_RATE,
                channels=AUDIO_CHANNELS,
                dtype="int16",
                callback=self.audio_callback,
            )
            self.audio_stream.start()
            print("[AUDIO] Recording started using AB13X USB microphone")

        except Exception as e:
            self.audio_stream = None
            print(f"[AUDIO] Failed to start recording: {e}")
            raise


    def stop_audio(self):
        if self.audio_stream:
            self.audio_stream.stop()
            self.audio_stream.close()
            self.audio_stream = None

        if self.audio_frames:
            data = np.concatenate(self.audio_frames, axis=0)
            with wave.open(self.audio_path, 'wb') as wf:
                wf.setnchannels(AUDIO_CHANNELS)
                wf.setsampwidth(2)  # int16 = 2 bytes
                wf.setframerate(AUDIO_SAMPLE_RATE)
                wf.writeframes(data.tobytes())
            print(f"[REC] Audio saved -> {self.audio_path}")
        else:
            print("[REC] No audio captured — check your microphone.")
            self.audio_path = None

    # ---- Video + recording control ----
    def start_recording(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.status_label.config(text="ERROR: could not open webcam")
            return

        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1:
            fps = 20.0

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.output_path = os.path.join(base_dir, f"session_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(self.output_path, fourcc, fps, (w, h))

        self.start_audio(timestamp)

        self.recording = True
        self.toggle_btn.config(text="Stop Recording")
        self.status_label.config(text="Recording...")
        print(f"\n[REC] Started recording -> {self.output_path}")

    def stop_recording(self):
        self.recording = False
        self.toggle_btn.config(text="Start Recording", state="disabled")
        self.status_label.config(text="Processing... check terminal")

        if self.writer:
            self.writer.release()
            self.writer = None
        if self.cap:
            self.cap.release()
            self.cap = None

        self.stop_audio()

        print(f"[REC] Stopped. Video saved to {self.output_path}")

        threading.Thread(target=self.post_process, args=(self.output_path, self.audio_path), daemon=True).start()

    def update_frame(self):
        if self.recording and self.cap is not None:
            success, frame = self.cap.read()
            if success:
                frame = cv2.flip(frame, 1)
                self.writer.write(frame)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb)

                display = frame.copy()
                status_text = "No face detected"

                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        mp_drawing.draw_landmarks(
                            image=display,
                            landmark_list=face_landmarks,
                            landmark_drawing_spec=self.drawing_spec,
                            connection_drawing_spec=self.drawing_spec)

                        face_3d, face_2d = [], []
                        for idx, lm in enumerate(face_landmarks.landmark):
                            if idx in (33, 263, 1, 61, 291, 199):
                                x, y = int(lm.x * display.shape[1]), int(lm.y * display.shape[0])
                                face_2d.append([x, y])
                                face_3d.append([x, y, lm.z])

                        face_2d = np.array(face_2d, dtype=np.float64)
                        face_3d = np.array(face_3d, dtype=np.float64)

                        focal_length = 1 * display.shape[1]
                        cam_matrix = np.array([[focal_length, 0, display.shape[0] / 2],
                                                [0, focal_length, display.shape[1] / 2],
                                                [0, 0, 1]])
                        dist_matrix = np.zeros((4, 1), dtype=np.float64)

                        _, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)
                        rmat, _ = cv2.Rodrigues(rot_vec)
                        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
                        x_ang, y_ang = angles[0] * 360, angles[1] * 360

                        if y_ang < -10:
                            status_text = "Looking Left - Distracted"
                            winsound.Beep(1000, 150)
                        elif y_ang > 10:
                            status_text = "Looking Right - Distracted"
                            winsound.Beep(1000, 150)
                        elif x_ang < -10:
                            status_text = "Looking Down"
                        elif x_ang > 10:
                            status_text = "Looking Up"
                        else:
                            status_text = "Focused"

                        cv2.putText(display, status_text, (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                self.status_label.config(text=status_text)

                img = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.config(image=imgtk)

        self.root.after(15, self.update_frame)

    def post_process(self, video_path, audio_path):
        print("\n" + "=" * 55)
        print(f"POST-PROCESSING: {video_path}")
        print("=" * 55)

        # --- 1. Gaze / eye-contact analysis (same interpreter) ---
        print("\n--- Gaze / eye-contact analysis ---")
        steady_pct = None
        try:
            gaze_results = gaze_analysis.analyze_video(video_path)
            gaze_analysis.summarize(gaze_results)
            detected = [r for r in gaze_results if r["face_found"]]
            if detected:
                steady_pct = 100 * sum(1 for r in detected if r["steady"]) / len(detected)
        except Exception as e:
            print(f"Gaze analysis failed: {e}")

        # --- 2. Facial expression analysis (deepface_env interpreter) ---
        print("\n--- Facial expression / emotion analysis (DeepFace) ---")
        emotion_output = ""
        if not os.path.exists(DEEPFACE_PYTHON):
            print(f"DeepFace python not found at: {DEEPFACE_PYTHON}")
        else:
            try:
                proc = subprocess.run(
                    [DEEPFACE_PYTHON, VIDEO_ANALYSIS_SCRIPT, video_path],
                    capture_output=True, text=True, timeout=600
                )
                emotion_output = proc.stdout
                print(emotion_output)
                if proc.stderr:
                    print("[stderr tail]", proc.stderr[-500:])
            except Exception as e:
                print(f"Emotion analysis failed: {e}")

        emotion_confidence = None
        for line in emotion_output.splitlines():
            if "confidence proxy" in line.lower():
                try:
                    emotion_confidence = float(line.split(":")[-1].strip().replace("%", ""))
                except ValueError:
                    pass

        # --- 3. Voice stress analysis (voice_project interpreter) ---
        print("\n--- Voice stress analysis ---")
        stress_level = None
        if not audio_path or not os.path.exists(audio_path):
            print("No audio file available — skipping stress analysis.")
        elif not os.path.exists(VOICE_PYTHON):
            print(f"Voice python not found at: {VOICE_PYTHON}")
        else:
            try:
                proc = subprocess.run(
                    [VOICE_PYTHON, VOICE_SCRIPT, audio_path],
                    capture_output=True, text=True, timeout=120
                )
                voice_output = proc.stdout
                print(voice_output)
                if proc.stderr:
                    print("[stderr tail]", proc.stderr[-500:])
                for line in voice_output.splitlines():
                    if "predicted stress level" in line.lower():
                        stress_level = line.split(":")[-1].strip()
            except Exception as e:
                print(f"Voice stress analysis failed: {e}")

        print("\n" + "=" * 55)
        print("FINAL COMBINED SUMMARY")
        print("=" * 55)
        print(f"Eye-contact steadiness : {steady_pct:.1f}%" if steady_pct is not None else "Eye-contact steadiness : unavailable")
        print(f"Expression confidence  : {emotion_confidence:.1f}%" if emotion_confidence is not None else "Expression confidence  : unavailable")
        print(f"Voice stress level     : {stress_level}" if stress_level else "Voice stress level     : unavailable")

        if steady_pct is not None and emotion_confidence is not None:
            overall = round((steady_pct + emotion_confidence) / 2, 1)
            print(f"\nOverall confidence score (gaze + expression): {overall}%")
        print("=" * 55 + "\n")

        self.status_label.config(text="Done — see terminal for full results")
        self.toggle_btn.config(state="normal")


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()