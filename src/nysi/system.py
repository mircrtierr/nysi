"""
Hardware & System Information Reporter displaying CPU model, cores, RAM, OS, Python, and NumPy versions.
"""

from dataclasses import asdict, dataclass
import os
import platform
import sys
import numpy as np


@dataclass
class SystemInformation:
    """System and Hardware information record."""

    operating_system: str
    os_release: str
    architecture: str
    python_version: str
    numpy_version: str
    cpu_model: str
    cpu_cores_logical: int
    ram_gb: float


def get_system_information() -> SystemInformation:
    """Detects and returns local system and hardware information."""
    os_name = platform.system()
    os_release = platform.release()
    arch = platform.machine()
    py_ver = sys.version.split()[0]
    np_ver = np.__version__
    cpu_cores = os.cpu_count() or 1

    # CPU model detection
    cpu_model = platform.processor() or "Unknown CPU"
    if sys.platform == "win32":
        cpu_model = os.environ.get("PROCESSOR_IDENTIFIER", cpu_model)

    # Memory detection
    ram_bytes = 0
    try:
        if sys.platform == "win32":
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_bytes = stat.ullTotalPhys
        elif hasattr(os, "sysconf"):
            ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except Exception:
        ram_bytes = 0

    ram_gb = float(ram_bytes) / (1024.0 ** 3) if ram_bytes > 0 else 0.0

    return SystemInformation(
        operating_system=os_name,
        os_release=os_release,
        architecture=arch,
        python_version=py_ver,
        numpy_version=np_ver,
        cpu_model=cpu_model,
        cpu_cores_logical=cpu_cores,
        ram_gb=ram_gb,
    )


def main() -> None:
    """CLI Entry point for python -m nysi.system."""
    info = get_system_information()
    print("=" * 60)
    print(" NYSI System & Hardware Information")
    print("=" * 60)
    print(f"OS Platform     : {info.operating_system} ({info.os_release})")
    print(f"Architecture    : {info.architecture}")
    print(f"Python Version  : {info.python_version}")
    print(f"NumPy Version   : {info.numpy_version}")
    print(f"CPU Model       : {info.cpu_model}")
    print(f"CPU Logical Core: {info.cpu_cores_logical}")
    print(f"RAM Footprint   : {info.ram_gb:.2f} GB" if info.ram_gb > 0 else "RAM Footprint   : Unknown")
    print("=" * 60)


if __name__ == "__main__":
    main()
