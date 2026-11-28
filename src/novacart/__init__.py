"""NovaCart: an end-to-end, AI-ready data engineering and churn-modelling workflow.

The package is organised as a set of small, single-responsibility modules that can
be composed into a CLI pipeline (``python -m novacart.cli run --stage all``) or
imported individually from the notebooks.

All data shipped with this project is **synthetic** and generated from a fixed
seed; no real customer, order or support records are used anywhere.
"""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["__version__"]
