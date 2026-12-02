"""TurboMuon-NS3: Pure JAX/XLA Fused Polar Newton-Schulz Optimizer."""

from turbomuon_ns3.optimizer import (
    TURBO_NS2_COEFFS,
    TURBO_NS3_COEFFS,
    TurboMuonConfig,
    classify_param,
    estimate_state_bytes,
    exact_polar_ns_flops,
    init_state,
    polar_ns3,
    update,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "TURBO_NS2_COEFFS",
    "TURBO_NS3_COEFFS",
    "TurboMuonConfig",
    "polar_ns3",
    "classify_param",
    "init_state",
    "update",
    "exact_polar_ns_flops",
    "estimate_state_bytes",
]
