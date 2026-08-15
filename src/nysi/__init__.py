"""
NYSI Package Foundation
An experimental AI system built progressively from the ground up.
"""

__version__ = "0.1.0"
__author__ = "NYSI Team"


def get_status() -> dict[str, str]:
    """Returns basic package metadata and status information."""
    return {
        "name": "nysi",
        "version": __version__,
        "status": "operational",
        "phase": "0 - Project Foundation",
    }
