"""Write the Python Package Index wheel lists used by this feasibility check."""
import json
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent

names = ["pupil-detectors", "pye3d", "pupil-labs-uvc", "numpy", "opencv-python", "opencv-python-headless", "sklearn", "scikit-learn", "matplotlib"]
summary = {}
for name in names:
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=30) as response:
            data = json.load(response)
    except Exception as error:
        print(name, "error:", error)
        continue
    latest = data["info"]["version"]
    entry = {"latest": latest, "requires_python": data["info"]["requires_python"], "requires_dist": data["info"]["requires_dist"], "releases": {}}
    for version, files in data["releases"].items():
        arm = [f["filename"] for f in files if "aarch64" in f["filename"] or "arm64" in f["filename"] or f["filename"].endswith("any.whl")]
        if name in ["numpy", "opencv-python", "opencv-python-headless", "sklearn", "scikit-learn", "matplotlib"] and version != latest:
            continue
        if files:
            entry["releases"][version] = {
                "arm_or_pure": arm,
                "file_count": len(files),
                "all_files": [f["filename"] for f in files] if name in ["pupil-detectors", "pye3d", "pupil-labs-uvc"] else None,
            }
    summary[name] = entry

with (BASE / "pypi-wheels.json").open("w") as output:
    json.dump(summary, output, indent=2)

uvc_entry = summary.get("pupil-labs-uvc")
if uvc_entry is not None:
    with (BASE / "pypi-uvc-wheels.json").open("w") as output:
        json.dump(uvc_entry, output, indent=2)

for name, entry in summary.items():
    print("==", name, "latest", entry["latest"], "python", entry["requires_python"], "deps", entry["requires_dist"])
    for version, release in entry["releases"].items():
        files = release["all_files"] if release["all_files"] is not None else release["arm_or_pure"]
        print(version, files)
