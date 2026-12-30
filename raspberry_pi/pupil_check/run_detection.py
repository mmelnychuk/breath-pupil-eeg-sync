#!/usr/bin/env python3
"""Run two-dimensional and three-dimensional pupil detection on the same saved frames."""
import copy
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from pupil_detectors import Detector2D
from pye3d.detector_3d import CameraModel, Detector3D, DetectorMode

BASE = Path(__file__).resolve().parent


def read_video(path):
    # The shared archive contains the exact grayscale frames decoded once on x86.
    # Independent video decoding differed by at most one intensity level.
    if path.suffix == ".npz":
        with np.load(path) as archive:
            return list(archive["frames"])
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    capture.release()
    if not frames:
        raise RuntimeError(f"Could not read any frames from {path}")
    return frames


def simple(value):
    if isinstance(value, dict):
        return {key: simple(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [simple(item) for item in value]
    if isinstance(value, np.ndarray):
        return simple(value.tolist())
    if isinstance(value, np.generic):
        return simple(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run(path, timestamps, focal_length):
    frames = read_video(path)
    height, width = frames[0].shape
    detector_2d = Detector2D()
    detector_3d = Detector3D(
        camera=CameraModel(focal_length=focal_length, resolution=[width, height]),
        long_term_mode=DetectorMode.blocking,
    )
    digest = hashlib.sha256()
    rows = []
    for index, frame in enumerate(frames):
        digest.update(frame.tobytes())
        timestamp = float(timestamps[index])

        start = time.perf_counter()
        result_2d = detector_2d.detect(frame)
        middle = time.perf_counter()

        # Pass the detection directly to the three-dimensional detector, as in
        # the official Pupil Labs example. The image itself is not shifted.
        input_3d = copy.deepcopy(result_2d)
        input_3d["timestamp"] = timestamp

        middle = time.perf_counter()
        result_3d = detector_3d.update_and_detect(input_3d, frame)
        end = time.perf_counter()

        rows.append(simple({
            "frame": index,
            "time_seconds": timestamp,
            "confidence_2d": result_2d["confidence"],
            "diameter_2d_pixels": result_2d["diameter"],
            "ellipse_2d": result_2d["ellipse"],
            "confidence_3d": result_3d["confidence"],
            "model_confidence_3d": result_3d["model_confidence"],
            "diameter_3d_mm": result_3d["diameter_3d"],
            "circle_3d_mm": result_3d["circle_3d"],
            "sphere_3d_mm": result_3d["sphere"],
            "ellipse_3d": result_3d["ellipse"],
            "processing_2d_milliseconds": (middle - start) * 1000,
            "processing_3d_milliseconds": (end - middle) * 1000,
        }))
    return {
        "video": str(path.relative_to(BASE)),
        "frame_count": len(frames),
        "width": width,
        "height": height,
        "decoded_frames_sha256": digest.hexdigest(),
        "focal_length_pixels": focal_length,
        "rows": rows,
    }


def main():
    architecture = platform.machine()
    cv2.setNumThreads(1)
    sample = BASE / "sample"
    calibration = json.loads((sample / "research" / "camera_properties.json").read_text())["right"]["camera_matrix"]
    timestamps = np.load(sample / "research" / "eye0_timestamps.npy")
    timestamps = timestamps - timestamps[0]

    research = run(
        sample / "research" / "eye0-first800-frames.npz",
        timestamps,
        float((calibration[0][0] + calibration[1][1]) / 2),
    )

    output = {
        "architecture": architecture,
        "python": sys.version,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["pupil-detectors", "pye3d", "numpy", "opencv-python"]
        },
        "research": research,
    }
    (BASE / "results").mkdir(exist_ok=True)
    destination = BASE / "results" / f"{architecture}.json"
    destination.write_text(json.dumps(output, allow_nan=False))
    print(f"Saved {len(research['rows'])} frames to {destination}")


if __name__ == "__main__":
    main()
