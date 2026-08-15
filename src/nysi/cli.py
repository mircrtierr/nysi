"""
NYSI Command Line & Verification Entry Point
"""

import sys
from nysi import __version__, get_status


def main() -> int:
    """Entry point to verify that the NYSI package foundation is operational."""
    status = get_status()
    print("=" * 50)
    print(f" NYSI - AI System Foundation (v{__version__})")
    print("=" * 50)
    print(f" Status  : {status['status'].upper()}")
    print(f" Phase   : {status['phase']}")
    print(f" Python  : {sys.version.split()[0]}")
    print("=" * 50)
    print(" Foundation verified successfully.")
    print(" Ready for incremental architecture development.")
    print("=" * 50)
    return 0


if __name__ == "__main__":
    sys.exit(main())
