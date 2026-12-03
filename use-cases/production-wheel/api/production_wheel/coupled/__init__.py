"""Rule-coupled frontier: block decomposition coordinated under plant-wide rule rows.

See ``frontier.build_coupled_frontier``. ``pricing`` builds the per-block pricing
models (highspy, no Pyomo) and ``master`` the portfolio master with rule rows.
"""

from .frontier import build_coupled_frontier

__all__ = ["build_coupled_frontier"]
