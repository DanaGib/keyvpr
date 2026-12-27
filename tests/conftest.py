"""Shared test settings."""
import os

# Tests run DINOv2 on CPU, where the xFormers attention kernels do not exist.
os.environ.setdefault("XFORMERS_DISABLED", "1")
