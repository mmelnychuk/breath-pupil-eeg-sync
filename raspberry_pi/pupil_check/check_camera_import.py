#!/usr/bin/env python3
"""Check that the camera library imports and can list connected devices."""
import importlib.metadata
import platform
import sys

import numpy as np
import uvc

print("Architecture:", platform.machine())
print("Python:", sys.version.split()[0])
print("Imported module:", uvc.__file__)
print("Distribution version:", importlib.metadata.version("pupil-labs-uvc"))
print("Capture class available:", hasattr(uvc, "Capture"))
print("Devices:", uvc.device_list())
