"""Run MediaPipe Pose Landmarker on a video and save every frame's landmarks.

Uses the MediaPipe Tasks API (the legacy `mp.solutions.pose` was removed in
0.10.3x). The model file is downloaded once to `models/` on first use.

Saved arrays (frames without a detected person are NaN):
    world       (T, 33, 3)  metres, origin at the hips, x right, y down
    image       (T, 33, 3)  normalized image coords (x, y in 0..1), z relative depth
    visibility  (T, 33)
    detected    (T,)        bool
    fps, width, height, source
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}


def ensure_model(variant: str = "full", folder: Path = Path("models")) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"pose_landmarker_{variant}.task"
    if not path.exists():
        print(f"Downloading MediaPipe pose model ({variant}) to {path} ...")
        urllib.request.urlretrieve(MODEL_URLS[variant], path)
    return path


def extract_legacy(video_path: Path, min_conf: float = 0.5, progress: bool = True,
                   model_complexity: int = 1) -> dict:
    """Same output as `extract`, using the legacy `mp.solutions.pose` API.

    For MediaPipe versions up to 0.10.14, which bundle the BlazePose models in
    the package, so no model download is needed.
    """
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)   # apply phone rotation metadata
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 180 == 90:
        w, h = h, w
    world, image, vis, det = [], [], [], []
    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=model_complexity,
                                min_detection_confidence=min_conf,
                                min_tracking_confidence=min_conf) as pose:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                im, wo = res.pose_landmarks.landmark, res.pose_world_landmarks.landmark
                image.append([[p.x, p.y, p.z] for p in im])
                world.append([[p.x, p.y, p.z] for p in wo])
                vis.append([p.visibility for p in im])
                det.append(True)
            else:
                image.append(np.full((33, 3), np.nan))
                world.append(np.full((33, 3), np.nan))
                vis.append(np.zeros(33))
                det.append(False)
            i += 1
            if progress and i % 100 == 0:
                print(f"  frame {i}/{n}")
    cap.release()
    return {
        "world": np.asarray(world, dtype=np.float32),
        "image": np.asarray(image, dtype=np.float32),
        "visibility": np.asarray(vis, dtype=np.float32),
        "detected": np.asarray(det, dtype=bool),
        "fps": np.float32(fps), "width": np.int32(w), "height": np.int32(h),
        "source": np.array(Path(video_path).name),
    }


def extract(video_path: Path, model_path: Path, min_conf: float = 0.5,
            progress: bool = True) -> dict:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)   # apply phone rotation metadata
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 180 == 90:
        w, h = h, w

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=min_conf,
        min_pose_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    world, image, vis, det = [], [], [], []
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                      int(round(1000 * i / fps)))
            if res.pose_landmarks:
                im, wo = res.pose_landmarks[0], res.pose_world_landmarks[0]
                image.append([[p.x, p.y, p.z] for p in im])
                world.append([[p.x, p.y, p.z] for p in wo])
                vis.append([p.visibility for p in im])
                det.append(True)
            else:
                image.append(np.full((33, 3), np.nan))
                world.append(np.full((33, 3), np.nan))
                vis.append(np.zeros(33))
                det.append(False)
            i += 1
            if progress and i % 100 == 0:
                print(f"  frame {i}/{n}")
    cap.release()
    return {
        "world": np.asarray(world, dtype=np.float32),
        "image": np.asarray(image, dtype=np.float32),
        "visibility": np.asarray(vis, dtype=np.float32),
        "detected": np.asarray(det, dtype=bool),
        "fps": np.float32(fps), "width": np.int32(w), "height": np.int32(h),
        "source": np.array(Path(video_path).name),
    }
