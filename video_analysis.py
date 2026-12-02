import sys
import cv2
from deepface import DeepFace
from collections import Counter
import time

DEFAULT_VIDEO_PATH = "confident.mp4"   # used only if no argument is passed
SAMPLE_EVERY_N_SECONDS = 1            # analyze 1 frame per second

def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps * SAMPLE_EVERY_N_SECONDS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"FPS: {fps:.1f} | Total frames: {total_frames} | Sampling every {frame_interval} frames")

    frame_count = 0
    results = []   # list of (timestamp_sec, dominant_emotion, emotion_scores)

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            timestamp = frame_count / fps
            try:
                analysis = DeepFace.analyze(
                    img_path=frame,
                    actions=['emotion'],
                    enforce_detection=False   # don't crash if no face found in a frame
                )
                # analyze() returns a list (one dict per face found)
                face_result = analysis[0]
                dominant = face_result['dominant_emotion']
                scores = face_result['emotion']

                results.append({
                    "time_sec": round(timestamp, 1),
                    "dominant_emotion": dominant,
                    "scores": scores
                })
                print(f"[{timestamp:5.1f}s] dominant: {dominant}")

            except Exception as e:
                print(f"[{timestamp:5.1f}s] no face detected / error: {e}")

        frame_count += 1

    cap.release()
    elapsed = time.time() - start_time
    print(f"\nProcessed video in {elapsed:.1f}s")

    summarize(results)
    return results


def summarize(results):
    if not results:
        print("No results to summarize.")
        return

    emotions = [r["dominant_emotion"] for r in results]
    counts = Counter(emotions)
    total = len(emotions)

    print("\n--- EMOTION SUMMARY ---")
    for emotion, count in counts.most_common():
        pct = (count / total) * 100
        print(f"{emotion:10s}: {pct:5.1f}%  ({count}/{total} samples)")

    # crude first-pass "confidence" heuristic — you'll refine this later
    positive = counts.get("happy", 0) + counts.get("neutral", 0)
    negative = counts.get("fear", 0) + counts.get("sad", 0) + counts.get("angry", 0)
    confidence_score = round((positive / total) * 100, 1) if total else 0
    print(f"\nRough confidence proxy (neutral+happy %): {confidence_score}%")


if __name__ == "__main__":
    video_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_VIDEO_PATH
    analyze_video(video_path)