"""
Path resolution for the parental-controls repo.

The project root is the parental-controls/ directory containing ai_grading/,
analysis/, conversations/, and scripts/.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def domain_path(domain: str) -> Path:
    """Return the project root (domain parameter kept for API compatibility)."""
    return _ROOT
