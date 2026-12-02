# \# CII RT-153 Machine Learning Library \& QC Staffing Analytics

# 

# A from-scratch, NumPy-based machine learning package (`project\_package`) paired with an applied industrial analytics notebook analyzing Construction Industry Institute (CII) Research Team 153 field rework and Quality Control (QC) staffing decisions.

# 

# \## Project Goals

# 

# 1\. \*\*Core ML Algorithms from Scratch (`src/project\_package/`):\*\* Implement foundational supervised and unsupervised algorithms using clean, vectorized NumPy operations, explicit fitted state (`NotFittedError`), input validation, and NumPy-style docstrings.

# 2\. \*\*Applied Industrial Analytics (`examples/`):\*\* Apply the package to the 80-project CII RT-153 Appendix F dataset (escalated from July 2001 to 2026 USD) to predict construction rework exposure (`rework\_pct`) and classify high-rework projects (`rework\_pct >= 5.0%`).

# 

# \## Installation \& Environment Setup

# 

# This repository uses \[`uv`](https://docs.astral.sh/uv/) for deterministic dependency management:

# 

# ```bash

# \# Create virtual environment and install package + dev tools

# uv sync --extra dev

