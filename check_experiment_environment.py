import platform
import sys
import os
import subprocess

import numpy as np
import scipy
import cv2
import pywt
import skimage
from scipy.fft import fft2, ifft2

print("=" * 65)
print("Experimental Environment")
print("=" * 65)

# 1. Operating system
print("Operating system:", platform.platform())
print("Architecture:", platform.machine())

# 2. CPU information
try:
    cpu = subprocess.check_output(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Processor).Name"
        ],
        text=True
    ).strip()

    print("CPU:", cpu)

except Exception:
    print("CPU:", platform.processor())

print("Logical CPU cores:", os.cpu_count())

# 3. RAM information
try:
    ram = subprocess.check_output(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_ComputerSystem)"
            ".TotalPhysicalMemory"
        ],
        text=True
    ).strip()

    ram_gb = int(ram) / (1024 ** 3)
    print(f"RAM: {ram_gb:.2f} GB")

except Exception:
    print("RAM: Please check Task Manager")

# 4. Python environment
print("Python version:", platform.python_version())
print("Python implementation:",
      platform.python_implementation())
print("Python compiler:", platform.python_compiler())
print("Python executable:", sys.executable)

# 5. Library versions
print("NumPy version:", np.__version__)
print("SciPy version:", scipy.__version__)
print("OpenCV version:", cv2.__version__)
print("PyWavelets version:", pywt.__version__)
print("Scikit-image version:", skimage.__version__)

# 6. FFT library
print("FFT library: scipy.fft")
print("FFT functions: fft2 and ifft2")

print("=" * 65)

# 7. Numerical library configuration
print("NumPy configuration:")
np.show_config()

print("SciPy configuration:")
scipy.show_config()