"""Standalone entry point for the opt-in MUSA CCBlade bridge gate.

This wrapper keeps the focused test runnable with the minimal offline toolchain
without loading WISDEM's project-wide ``conftest.py`` (which intentionally
expects the full OpenMDAO dependency set).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


_source = Path(__file__).resolve().parents[1] / "wisdem" / "test" / "test_ccblade" / "test_musa_bem.py"
_spec = importlib.util.spec_from_file_location("_ccblade_musa_tests", _source)
if _spec is None or _spec.loader is None:  # pragma: no cover
    raise RuntimeError(f"unable to load {_source}")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

test_radial_station_musa_matches_frozen_fortran_oracle = _module.test_radial_station_musa_matches_frozen_fortran_oracle
test_musa_bridge_rejects_cpu_fallback = _module.test_musa_bridge_rejects_cpu_fallback
test_representative_ccblade_entrypoint_matrix = _module.test_representative_ccblade_entrypoint_matrix
