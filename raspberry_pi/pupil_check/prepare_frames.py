#!/usr/bin/env python3
"""Save shared grayscale frames so that both architectures receive identical input."""
import json

import msgpack
import numpy as np
from run_detection import BASE, read_video


def main():
    folder = BASE / "sample" / "research"
    clip = folder / "eye0-first800.mkv"
    if not clip.is_file():
        raise FileNotFoundError(
            f"The 800-frame clip is missing: {clip}. "
            "Keep the committed clip, or run fetch_sources_and_samples.sh to download and cut it."
        )
    frames = np.stack(read_video(clip))
    np.savez_compressed(folder / "eye0-first800-frames.npz", frames=frames)
    with (folder / "camera_properties.p").open("rb") as source:
        calibration = msgpack.unpack(source, raw=False)
    (folder / "camera_properties.json").write_text(json.dumps(calibration, indent=2))
    print(f"Saved {len(frames)} shared frames.")


if __name__ == "__main__":
    main()
