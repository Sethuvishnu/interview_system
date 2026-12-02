"""
gaze_analysis.py

Eye-contact / gaze-stability analyzer, meant to complement video_analysis.py's
emotion pipeline with a signal that actually correlates with perceived confidence.

Usage:
    python gaze_analysis.py path/to/video.mp4

Requires:
    pip install mediapipe opencv-python
"""

import sys
import cv2
import mediapipe as mp
import numpy as np

# Landmark indices (with refine_landmarks=True, which unlocks iris points)
LEFT_IRIS = 468
LEFT_EYE_INNER, LEFT_EYE_OUTER = 133, 33
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 159, 145

RIGHT_IRIS = 473
RIGHT_EYE_INNER, RIGHT_EYE_OUTER = 362, 263
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 386, 374

# How far from center (0.5) the gaze ratio can drift before we call it "looking away"
GAZE_DEVIATION_THRESHOLD = 0.18


def gaze_ratio(iris, inner, outer, top, bottom):
    """Returns (horizontal_ratio, vertical_ratio), each ~0.5 when centered."""
    h_range = outer[0] - inner[0]
    v_range = bottom[1] - top[1]
    if h_range == 0 or v_range == 0:
        return 0.5, 0.5
    h_ratio = (iris[0] - inner[0]) / h_range
    v_ratio = (iris[1] - top[1]) / v_range
    return h_ratio, v_ratio


def analyze_video(video_path, sample_seconds_interval=1.0):
    mp_face_mesh = mp.solutions.face_mesh
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_every = max(1, int(fps * sample_seconds_interval))

    print(f"FPS: {fps:.1f} | Total frames: {total_frames} | Sampling every {sample_every} frames")

    results = []
    frame_idx = 0

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_every == 0:
                h, w, _ = frame.shape
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)

                timestamp = frame_idx / fps

                if res.multi_face_landmarks:
                    lm = res.multi_face_landmarks[0].landmark

                    def pt(i):
                        return (lm[i].x * w, lm[i].y * h)

                    lh, lv = gaze_ratio(
                        pt(LEFT_IRIS), pt(LEFT_EYE_INNER), pt(LEFT_EYE_OUTER),
                        pt(LEFT_EYE_TOP), pt(LEFT_EYE_BOTTOM),
                    )
                    rh, rv = gaze_ratio(
                        pt(RIGHT_IRIS), pt(RIGHT_EYE_INNER), pt(RIGHT_EYE_OUTER),
                        pt(RIGHT_EYE_TOP), pt(RIGHT_EYE_BOTTOM),
                    )

                    h_ratio = (lh + rh) / 2
                    v_ratio = (lv + rv) / 2
                    deviation = max(abs(h_ratio - 0.5), abs(v_ratio - 0.5))
                    steady = deviation <= GAZE_DEVIATION_THRESHOLD

                    status = "steady (eye contact)" if steady else "looking away"
                    print(f"[{timestamp:5.1f}s] gaze: {status:<22} (deviation={deviation:.2f})")

                    results.append({"timestamp": timestamp, "steady": steady, "deviation": deviation, "face_found": True})
                else:
                    print(f"[{timestamp:5.1f}s] gaze: no face detected")
                    results.append({"timestamp": timestamp, "steady": False, "deviation": None, "face_found": False})

            frame_idx += 1
 
    cap.release()
    return results


def summarize(results):
    detected = [r for r in results if r["face_found"]]
    if not detected:
        print("\nNo face detected in any sampled frame.")
        return

    steady_count = sum(1 for r in detected if r["steady"])
    total = len(detected)
    steady_pct = 100 * steady_count / total
    avg_deviation = np.mean([r["deviation"] for r in detected])

    print("\n--- GAZE / EYE-CONTACT SUMMARY ---")
    print(f"steady (eye contact) : {steady_pct:5.1f}%  ({steady_count}/{total} samples)")
    print(f"looking away          : {100 - steady_pct:5.1f}%  ({total - steady_count}/{total} samples)")
    print(f"avg gaze deviation    : {avg_deviation:.3f}  (0 = perfectly centered)")
    print(f"\nEye-contact confidence proxy: {steady_pct:.1f}%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python gaze_analysis.py <video_path>")
        sys.exit(1)

    video_path = sys.argv[1]
    results = analyze_video(video_path)
    print(f"\nProcessed {len(results)} sampled frames.")
    summarize(results)