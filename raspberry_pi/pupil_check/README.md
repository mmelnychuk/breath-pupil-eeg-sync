# Pupil Labs pupil detection, recompiled for Raspberry Pi and tested

We recompiled Pupil Labs' open-source pupil detection software for 64-bit ARM, the processor type used in the Raspberry Pi 5, with no changes to its source code. We then ran it on 800 frames of a real eye recording and compared it with the same software on an ordinary x86 computer. Both found the pupil with confidence above 0.6 in 96.6% of frames, and the two-dimensional pupil diameters were identical.

![Chart comparing x86 and emulated 64-bit ARM pupil detection.](pupil-arm-check.png)

This is a feasibility check: the ARM version ran under emulation, not on a real Raspberry Pi. Real Raspberry Pi speed, live camera capture, dropped frames, power, heat and synchronisation are still untested. The notes, scripts and the 800-frame clip are in this folder.

## Environment

The host computer was an x86_64 machine running Debian 13. The ARM environment is Debian 12 (Bookworm), created with debootstrap and run through Quick Emulator (QEMU) user-mode emulation. Raspberry Pi operating system is also based on Debian, but this environment is not Raspberry Pi operating system itself.

Both architectures used Python 3.11: Python 3.11.2 on ARM and Python 3.11.18 on x86. Newer Python versions were not tested.

To set up emulation, the host needed the qemu-user-static and debootstrap packages. The binary format registration filesystem was initially not mounted. Mounting it and registering the static QEMU emulator solved that problem. The first bootstrap attempt failed before that registration.

## Published installation packages

On the Python Package Index, checked on 30 December 2026:

- pupil-detectors 2.0.2 has no published Linux 64-bit ARM wheel (a prebuilt Python package). Its Linux wheels are for x86_64 and Python 3.6 to 3.11, and there is a source distribution.
- pye3d 0.3.2 likewise has no published Linux 64-bit ARM wheel. Its Linux wheels are for x86_64 and Python 3.6 to 3.11, and there is a source distribution.
- pyuvc is published as pupil-labs-uvc. Versions 1.0.3, 1.0.4, 1.0.6, 1.0.7 and 1.0.8 include Linux 64-bit ARM wheels for Python 3.8 to 3.13. Version 1.0.8 requires version 2.28 or later of the GNU C library, and Debian 12 has version 2.36. This published camera wheel was not installed or tested.
- Numerical Python (NumPy) and the Open Source Computer Vision library (OpenCV) publish Linux 64-bit ARM wheels. OpenCV means the library named opencv-python.
- The dependency cysignals 1.11.4 has no Linux 64-bit ARM wheel and was compiled from source on ARM. Neither that version nor the latest checked version, 1.13.1, publishes a Linux 64-bit ARM wheel for Python 3.11. The latest version has Linux 64-bit ARM wheels for Python 3.13 to 3.15.

Running `python3 check_pypi.py` writes the detailed package lists. Those list files are not committed.

## Builds

All three libraries compiled successfully without changes to their source code. The build script saves the compiled wheels in a wheels folder. Those wheels are not committed. Exact source commits are in versions.txt.

- pupil-detectors 2.0.2 provides two-dimensional detection.
- pye3d provides the three-dimensional eye model. The current upstream commit was used, and its installed version was labelled 0.3.2. The Python files that differ between this commit and the published 0.3.2 wheel differ only in blank lines. Both architectures used exactly the same source.
- pyuvc was built from upstream commit 7a018b3, including its bundled fork of libuvc, with FORCE_LOCAL_LIBUVC_BUILD=ON. The camera library imports as uvc. It found no devices, as expected because no camera was connected. Only compilation, importing and device enumeration were tested. The separately cloned latest libuvc repository was not built on its own.

The ARM system packages used were ca-certificates, build-essential, cmake, pkg-config, git, python3, python3-dev, python3-venv, python3-pip, libusb-1.0-0-dev, libturbojpeg0-dev, libjpeg-dev, libgl1, libglib2.0-0, libeigen3-dev, libudev-dev, file and libopencv-dev. The first native attempt failed because libopencv-dev was missing; installing it fixed the build. The ARM OpenCV development package is version 4.6.0, whereas the x86 host has version 4.10.0.

Both environments used the same Python package versions, including NumPy 1.26.4, opencv-python 4.10.0.84, cysignals 1.11.4 and Cython 3.0.12. These were chosen for compatibility with the older detector code. Newer NumPy and OpenCV versions were not tested.

## Sample video

The main sample is a real eye recording published by Pupil Labs in the repository https://github.com/pupil-labs/petersch_dierkes_brm_2021_data_materials, file data/subject_01-B1/001/eye0.mp4. It accompanies the paper by Bernhard Petersch and Kai Dierkes, "Gaze-angle dependency of pupil-size measurements in head-mounted eye tracking". The test used the first 800 consecutive frames, about 12.9 seconds, at 400 by 400 pixels.

The 800-frame clip, its timestamps, the camera calibration and the source readme are committed in sample/research/. The credit and licence note sit next to the clip in sample/research/CREDIT.txt. The recording is from Bernhard Petersch and Kai Dierkes of Pupil Labs and accompanies their paper "Gaze-angle dependency of pupil-size measurements in head-mounted eye tracking". The source repository is https://github.com/pupil-labs/petersch_dierkes_brm_2021_data_materials. That repository does not state a licence for the data. Any licence on this repository does not cover the clip or the images made from it.

The accompanying journal article is published under a Creative Commons licence, but that does not by itself establish the licence of the separate data files.

The fetch script uses the committed clip when it is present. If the clip is missing, the script downloads the full original recording and cuts the first 800 frames. The full original recording is not committed. The fetch script also downloads an additional real eye video from https://github.com/pupil-labs/pl-recover-recording, under src/pupil_labs/recover_recording/reference-videos/. That repository uses the Massachusetts Institute of Technology (MIT) licence. This additional video was not used for the measurements, because the main recording includes camera calibration and timestamps and gives a clearer view of the eye. The additional video is not committed.

The test videos in the main Pupil Labs pupil repository were inspected and rejected because the checked frames did not show an eye.

When each architecture decoded the compressed video independently, some pixels differed by one intensity level out of 255. The final comparison therefore uses one shared archive of decoded grayscale frames. prepare_frames.py regenerates that archive from the committed clip. The decoded frames archive is not committed. The comparison script writes the numerical results. An earlier comparison that decoded the video separately on each architecture was also written by that script. Those result files are not committed.

## Detection settings

Both detectors used their default settings. The three-dimensional detector ran in blocking mode so that fitting would finish in a deterministic order. The recorded timestamps were used. The camera focal length was taken from the recording's calibration, as the average of its horizontal and vertical focal lengths in pixels.

The two-dimensional detections were passed directly to the three-dimensional detector, as in the official Pupil Labs example. An initial native trial shifted the detected centres to account for the optical centre offset, and another trial removed lens distortion. Both gave less plausible three-dimensional estimates on this segment, so the final test used the direct approach.

## Results

The measurements below are for the same 800 frames on both architectures.

- Two-dimensional confidence was above 0.6 in 773 frames (96.625 percent) on both x86 and ARM.
- The three-dimensional output confidence, which is derived from the two-dimensional detection, was above 0.6 in 763 frames (95.375 percent) on both.
- In 734 frames (91.75 percent), the three-dimensional output also had a model confidence above 0.6. The model confidence falls when the fitted eye is outside the range that the library considers plausible.
- Two-dimensional diameters were exactly equal on ARM and x86 in all 800 frames.
- Among the 734 frames with reliable three-dimensional output, the maximum difference between ARM and x86 diameters was 0.000000075 millimetres. Across all 800 frames, including unreliable ones, the maximum difference was 0.0066 millimetres.
- The reliable three-dimensional diameters had a median of 3.235 millimetres and ranged from 1.030 to 4.408 millimetres. The smallest values occurred during the first second, while the eye was opening and the model was settling.

The pye3d output field diameter_3d is twice the radius of the fitted pupil circle. The library's integration tests label this radius in millimetres, and its changelog describes the eye centre coordinates in millimetres. The model assumes a fixed eye radius of 10.392 millimetres. The measured values are consistent with millimetres, but there is no independent measurement of the actual pupil to establish absolute accuracy.

The figure pupil-arm-check.png shows cropped views of four frames and the diameter traces. The four overlaid ellipses were visually checked and sit on the pupil boundary.

On native x86, the mean processing time was 1.014 milliseconds per frame for two-dimensional detection and 0.796 milliseconds for three-dimensional detection, or 1.810 milliseconds combined. These times exclude video decoding and saving. Times measured under ARM emulation are not reported as Raspberry Pi performance.

## Remaining unknowns and risks

Real Raspberry Pi speed, live camera capture, frame drops, power consumption, heat and synchronisation with the electroencephalography headset and breathing sensor were not tested. It is reasonable to expect the same builds to run on a 64-bit Raspberry Pi, but that remains an inference.

The three-dimensional estimate needs a short settling period and should be filtered using both confidence values. Each person's camera should be calibrated for accurate physical measurements. Non-root camera access on the Raspberry Pi will require permissions for the camera's Universal Serial Bus device, as described in the pyuvc documentation.

## Reproducing the check

Run these commands from this folder, wherever the repository is checked out. Each script finds this folder from its own location, so the same commands work if the current directory is somewhere else and the script is called by path.

1. Install the host tools with: sudo apt-get install qemu-user-static debootstrap debian-archive-keyring
2. Download the sources, and download any missing sample files, with: bash fetch_sources_and_samples.sh
3. Create the ARM environment and build the libraries with: bash setup_arm.sh
4. On the x86 host, install g++, libopencv-dev, libeigen3-dev, libusb-1.0-0-dev and libturbojpeg0-dev, then run: bash install.sh "$PWD" x86_64 /path/to/python3.11
5. If the shared frames do not exist, run: .venv-x86_64/bin/python prepare_frames.py
6. Run both detections, the camera import checks and the comparison with: bash run_checks.sh

On a Raspberry Pi itself, install the same Debian system packages and run install.sh with this folder and the Python path on that machine.

The scripts create hidden folders for the ARM environment, the Python environments and the intermediate build files. Those folders, the logs, the results and the generated package lists are not committed.
