"""Concrete broker adapters for :mod:`quantlib.execution`.

Kept in a subpackage so optional third-party SDKs (futu-api, alpaca-trade-api)
stay lazily imported and out of the core execution module's import path.
"""
from __future__ import annotations


def get_broker(name: str, **kwargs):
    """Factory: ``"sim"`` → SimulatedBroker, ``"futu"`` → FutuPaperBroker."""
    key = name.lower()
    if key in ("sim", "simulated"):
        from quantlib.execution import SimulatedBroker
        return SimulatedBroker(**kwargs)
    if key in ("futu", "futubull", "moomoo"):
        from quantlib.brokers.futu import FutuPaperBroker
        return FutuPaperBroker(**kwargs)
    raise ValueError(f"unknown broker '{name}' (expected 'sim' or 'futu')")


__all__ = ["get_broker"]
