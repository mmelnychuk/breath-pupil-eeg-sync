#!/usr/bin/env python3
"""Compare ARM and x86 detection results, check physical units, and save one figure."""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent


def values(rows, key):
    return np.array([np.nan if row[key] is None else row[key] for row in rows], dtype=float)


def differences(first, second, mask):
    valid = mask & np.isfinite(first) & np.isfinite(second)
    delta = np.abs(first[valid] - second[valid])
    if not len(delta):
        return {"frames": 0}
    return {
        "frames": int(valid.sum()),
        "mean_absolute": float(delta.mean()),
        "median_absolute": float(np.median(delta)),
        "percentile_95_absolute": float(np.percentile(delta, 95)),
        "maximum_absolute": float(delta.max()),
        "exactly_equal_frames": int(np.sum(delta == 0)),
    }


def main():
    all_data = {
        architecture: json.loads((BASE / "results" / f"{architecture}.json").read_text())
        for architecture in ["x86_64", "aarch64"]
    }
    x = all_data["x86_64"]["research"]
    a = all_data["aarch64"]["research"]
    assert x["decoded_frames_sha256"] == a["decoded_frames_sha256"], "The decoded frames differ."
    assert x["frame_count"] == a["frame_count"]

    summary = {
        "frame_count": x["frame_count"],
        "identical_decoded_frames": True,
        "decoded_frames_sha256": x["decoded_frames_sha256"],
        "resolution": [x["width"], x["height"]],
    }
    good = {}
    for architecture, data in [("x86_64", x), ("aarch64", a)]:
        rows = data["rows"]
        confidence_2d = values(rows, "confidence_2d")
        confidence_3d = values(rows, "confidence_3d")
        model = values(rows, "model_confidence_3d")
        diameter_3d = values(rows, "diameter_3d_mm")
        reliable_3d = (confidence_3d > 0.6) & (model > 0.6) & np.isfinite(diameter_3d)
        good[architecture] = {
            "2d": confidence_2d > 0.6,
            "3d": confidence_3d > 0.6,
            "reliable_3d": reliable_3d,
        }
        count = len(rows)
        summary[architecture] = {
            "confidence_2d_above_0.6_count": int(np.sum(confidence_2d > 0.6)),
            "confidence_2d_above_0.6_percent": float(100 * np.mean(confidence_2d > 0.6)),
            "confidence_3d_above_0.6_count": int(np.sum(confidence_3d > 0.6)),
            "confidence_3d_above_0.6_percent": float(100 * np.mean(confidence_3d > 0.6)),
            "reliable_3d_count": int(reliable_3d.sum()),
            "reliable_3d_percent": float(100 * reliable_3d.mean()),
            "reliable_3d_diameter_mm": {
                "minimum": float(np.min(diameter_3d[reliable_3d])),
                "median": float(np.median(diameter_3d[reliable_3d])),
                "maximum": float(np.max(diameter_3d[reliable_3d])),
            },
            "median_2d_diameter_pixels_confident": float(np.median(values(rows, "diameter_2d_pixels")[confidence_2d > 0.6])),
        }

    xr, ar = x["rows"], a["rows"]
    every = np.ones(x["frame_count"], dtype=bool)
    summary["arm_x86_differences"] = {
        "diameter_2d_pixels_both_confident": differences(
            values(xr, "diameter_2d_pixels"), values(ar, "diameter_2d_pixels"),
            good["x86_64"]["2d"] & good["aarch64"]["2d"]),
        "diameter_2d_pixels_all_frames": differences(
            values(xr, "diameter_2d_pixels"), values(ar, "diameter_2d_pixels"), every),
        "diameter_3d_mm_both_reliable": differences(
            values(xr, "diameter_3d_mm"), values(ar, "diameter_3d_mm"),
            good["x86_64"]["reliable_3d"] & good["aarch64"]["reliable_3d"]),
        "diameter_3d_mm_all_frames": differences(
            values(xr, "diameter_3d_mm"), values(ar, "diameter_3d_mm"), every),
        "confidence_2d_all_frames": differences(
            values(xr, "confidence_2d"), values(ar, "confidence_2d"), every),
    }
    centres = []
    for xrow, arow, both in zip(xr, ar, good["x86_64"]["2d"] & good["aarch64"]["2d"]):
        if both:
            centres.append(np.linalg.norm(
                np.array(xrow["ellipse_2d"]["center"]) - np.array(arow["ellipse_2d"]["center"])))
    summary["arm_x86_maximum_2d_centre_difference_pixels"] = float(max(centres)) if centres else None
    summary["threshold_disagreement_frames_2d"] = int(np.sum(good["x86_64"]["2d"] != good["aarch64"]["2d"]))

    time_2d = values(xr, "processing_2d_milliseconds")
    time_3d = values(xr, "processing_3d_milliseconds")
    summary["native_x86_milliseconds_per_frame"] = {
        name: {
            "mean": float(np.mean(array)),
            "median": float(np.median(array)),
            "percentile_95": float(np.percentile(array, 95)),
        }
        for name, array in [("two_dimensional", time_2d), ("three_dimensional", time_3d), ("combined", time_2d + time_3d)]
    }

    # The library reports the corrected three-dimensional diameter as twice the
    # radius of the fitted pupil circle, with an assumed fixed eyeball radius.
    unit_checks = {}
    for architecture, data in [("x86_64", x), ("aarch64", a)]:
        rows = [row for row, valid in zip(data["rows"], good[architecture]["reliable_3d"])]
        unit_checks[architecture] = {
            "maximum_difference_between_diameter_and_twice_radius": float(max(
                abs(row["diameter_3d_mm"] - 2 * row["circle_3d_mm"]["radius"]) for row in rows)),
            "eyeball_radius": sorted(set(row["sphere_3d_mm"]["radius"] for row in rows)),
            "median_eye_distance_from_camera": float(np.median([row["sphere_3d_mm"]["center"][2] for row in rows])),
        }
    summary["unit_checks"] = unit_checks

    reliable = np.flatnonzero(good["aarch64"]["reliable_3d"] & good["x86_64"]["reliable_3d"])
    # Skip the first second, when the eye is opening and the eye model is still settling.
    settled = reliable[reliable >= 60]
    selected = [int(settled[int(round(position))]) for position in np.linspace(0, len(settled) - 1, 4)]
    summary["figure_frames"] = selected

    with np.load(BASE / x["video"]) as archive:
        stored_frames = archive["frames"]
    frames = {
        index: cv2.cvtColor(stored_frames[index], cv2.COLOR_GRAY2RGB)
        for index in selected
    }

    figure = plt.figure(figsize=(14, 9))
    grid = figure.add_gridspec(3, 4, height_ratios=[1.5, 1, 1])
    for column, index in enumerate(selected):
        axis = figure.add_subplot(grid[0, column])
        frame = frames[index]
        axis.imshow(cv2.resize(frame, (800, 800), interpolation=cv2.INTER_CUBIC), extent=(-0.5, 399.5, 399.5, -0.5))
        from matplotlib.patches import Ellipse
        for data, colour, style, label in [
            (x, "red", "-", "x86"),
            (a, "lime", "--", "64-bit ARM"),
        ]:
            ellipse = data["rows"][index]["ellipse_2d"]
            # OpenCV and both plotted ellipses use full axis lengths here.
            axis.add_patch(Ellipse(
                xy=ellipse["center"], width=ellipse["axes"][0], height=ellipse["axes"][1],
                angle=ellipse["angle"], fill=False, edgecolor=colour, linestyle=style,
                linewidth=1.7, label=label))
        row = ar[index]
        centre_x, centre_y = row["ellipse_2d"]["center"]
        axis.set_xlim(centre_x - 90, centre_x + 90)
        axis.set_ylim(centre_y + 90, centre_y - 90)
        axis.set_title(
            f"Frame {index}, confidence {row['confidence_2d']:.2f}" + chr(10) + 
            f"{row['diameter_2d_pixels']:.1f} pixels, {row['diameter_3d_mm']:.2f} millimetres",
            fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])
        if column == 0:
            axis.legend(loc="lower left", fontsize=8)

    time = values(xr, "time_seconds")
    for line, (key, group, ylabel) in enumerate([
        ("diameter_2d_pixels", "2d", "Two-dimensional diameter" + chr(10) + "(pixels)"),
        ("diameter_3d_mm", "reliable_3d", "Three-dimensional diameter" + chr(10) + "(millimetres)"),
    ], start=1):
        axis = figure.add_subplot(grid[line, :])
        for architecture, data, colour, style, label in [
            ("x86_64", x, "tab:red", "-", "x86"),
            ("aarch64", a, "tab:blue", "--", "64-bit ARM"),
        ]:
            trace = values(data["rows"], key).copy()
            trace[~good[architecture][group]] = np.nan
            axis.plot(time, trace, color=colour, linestyle=style, linewidth=1.4, label=label)
        for index in selected:
            axis.axvline(time[index], color="grey", alpha=0.3, linewidth=0.8)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(loc="lower left" if line == 1 else "lower right", fontsize=8)
        if line == 2:
            axis.set_xlabel("Time from the start of the recording (seconds)")
    figure.suptitle(
        "Pupil Labs detection on a real Pupil Labs eye recording: x86 and emulated 64-bit ARM" + chr(10) + 
        "Traces omit low-confidence frames; the three-dimensional trace also omits eye models flagged as out of range.",
        fontsize=12)
    figure.tight_layout()
    figure.savefig(BASE / "pupil-arm-check.png", dpi=140)
    (BASE / "results" / "comparison.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
