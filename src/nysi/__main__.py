"""
Module execution entry point for `python -m nysi`.
"""

import sys
from nysi.cli import main

if __name__ == "__main__":
    sys.exit(main())
