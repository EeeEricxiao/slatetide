"""Stochastic slate policies and their off-policy diagnostics."""

__version__ = "0.1.0"

from .allocation import Allocation, allocate
from .policy import Policy, solve

__all__ = ["Allocation", "Policy", "allocate", "solve"]
