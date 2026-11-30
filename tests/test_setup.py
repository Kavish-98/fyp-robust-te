"""Phase 0: confirms the package is installed and the solver is reachable.
Real tests (MLU by hand, LP correctness, greedy vs brute force) arrive in later phases."""

import cvxpy as cp

import robust_te


def test_package_imports():
    assert robust_te.__version__ == "0.1.0"


def test_highs_available():
    assert "HIGHS" in cp.installed_solvers()
