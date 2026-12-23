"""Explicit MUSA radial-station bridge for the CCBlade ``_bem`` boundary.

The normal :mod:`wisdem.ccblade.ccblade` implementation continues to use the
unmodified Fortran extension on CPU.  This module is an opt-in production
slice: callers provide contiguous ``torch.float64`` tensors on a MUSA device,
and the separately compiled mcc library evaluates the radial-station
``relativeWind`` and ``inductionFactors`` symbols in place.  Host tensors and
implicit CPU fallback are intentionally rejected.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Mapping


_MAX_DIRECTIONS = 16
_LIBRARY = None


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise RuntimeError("CCBlade MUSA support requires the provisioned torch/torch_musa runtime") from exc
    # torch 2.9 can autoload private-use backends, but an explicitly imported
    # torch build may have autoload disabled.  Importing torch_musa here keeps
    # the public bridge deterministic without ever changing a CPU tensor into
    # a MUSA tensor.
    if not hasattr(torch, "musa"):
        try:
            import torch_musa  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on optional runtime
            raise RuntimeError("CCBlade MUSA support requires torch_musa") from exc
    return torch


def _library_path() -> Path:
    configured = os.environ.get("WISDEM_CCBlade_MUSA_LIB") or os.environ.get("WISDEM_CCBLADE_MUSA_LIB")
    candidates = []
    if configured:
        candidates.append(Path(configured))
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / "libccblade_musa.so",
            here / "_ccblade_musa.so",
            here / "musa_bem.so",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    recipe = (
        "mcc -x musa --offload-arch=mp_31 -std=c++17 -O2 -fPIC -shared "
        "wisdem/ccblade/musa_bem.cpp -o <output>/libccblade_musa.so "
        "-L/usr/local/musa/lib -lmusart -Wl,-rpath,/usr/local/musa/lib"
    )
    raise RuntimeError(
        "CCBlade MUSA library is not built; set WISDEM_CCBlade_MUSA_LIB. "
        f"Offline build recipe: {recipe}"
    )


def _library():
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = ctypes.CDLL(str(_library_path()))
        _LIBRARY.ccblade_musa_device.restype = ctypes.c_int
        _LIBRARY.ccblade_musa_relative_wind.restype = ctypes.c_int
        _LIBRARY.ccblade_musa_induction_factors.restype = ctypes.c_int
    return _LIBRARY


def _pointer(tensor):
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _check_tensor(name, value, n=None):
    torch = _torch()
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor on MUSA (CPU fallback is disabled)")
    if value.device.type != "musa":
        raise ValueError(f"{name} is on {value.device}; a MUSA tensor is required (CPU fallback is disabled)")
    if value.dtype != torch.float64:
        raise TypeError(f"{name} must have dtype torch.float64 to match Fortran double precision")
    if value.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if n is not None and value.numel() != n:
        raise ValueError(f"{name} has {value.numel()} stations; expected {n}")
    if not value.is_contiguous():
        value = value.contiguous()
    return value


def _station(value, name, n, device):
    torch = _torch()
    if isinstance(value, torch.Tensor):
        value = _check_tensor(name, value, n)
        if value.device != device:
            raise ValueError(f"{name} is on {value.device}; all radial-station tensors must share {device}")
        return value
    return torch.full((n,), float(value), dtype=torch.float64, device=device)


def _directions(derivatives, names, n, device):
    """Normalize a direction mapping to contiguous ``(ndirs, n)`` tensors."""

    torch = _torch()
    if derivatives is None:
        return 0, {name: None for name in names}
    if not isinstance(derivatives, Mapping):
        raise TypeError("derivatives must be a mapping of input name to (ndirs, n) tensors")

    present = [derivatives[name] for name in names if name in derivatives]
    if not present:
        raise ValueError("derivatives mapping must contain at least one input direction")
    first = present[0]
    if not isinstance(first, torch.Tensor) or first.device.type != "musa" or first.dtype != torch.float64:
        raise TypeError("derivative directions must be float64 MUSA tensors")
    if first.ndim != 2:
        raise ValueError("derivative directions must have shape (ndirs, n)")
    if first.shape[1] == n:
        ndirs = int(first.shape[0])
    elif first.shape[0] == n:
        ndirs = int(first.shape[1])
    else:
        raise ValueError("derivative direction shape must be (ndirs, n)")
    if ndirs < 1 or ndirs > _MAX_DIRECTIONS:
        raise ValueError(f"ndirs must be between 1 and {_MAX_DIRECTIONS}")

    normalized = {}
    for name in names:
        value = derivatives.get(name)
        if value is None:
            normalized[name] = torch.zeros((ndirs, n), dtype=torch.float64, device=device)
            continue
        if not isinstance(value, torch.Tensor) or value.device.type != "musa" or value.dtype != torch.float64 or value.ndim != 2:
            raise TypeError(f"d{name} must be a two-dimensional float64 MUSA tensor")
        if value.device != device:
            raise ValueError(f"d{name} is on {value.device}; all radial-station tensors must share {device}")
        # ``(ndirs, n)`` is the documented layout.  When the dimensions are
        # equal the two interpretations are indistinguishable, so preserve
        # the canonical orientation instead of silently transposing it.
        if n != ndirs and tuple(value.shape) == (n, ndirs):
            value = value.transpose(0, 1)
        if tuple(value.shape) != (ndirs, n):
            raise ValueError(f"d{name} must have shape ({ndirs}, {n})")
        normalized[name] = value.contiguous()
    return ndirs, normalized


def _status(status, operation):
    if status:
        raise RuntimeError(
            f"MUSA {operation} failed with native status {status}; no CPU fallback was attempted"
        )


def device_index():
    """Return the native current MUSA device used by the bridge."""

    return int(_library().ccblade_musa_device())


def _relative_wind_call(values, dirs, outputs, derivative_outputs, ndirs):
    # Torch may have queued producers on its current stream.  The native
    # entry point launches on the MUSA runtime stream and synchronizes before
    # returning, so establish an explicit ordering at both boundaries.
    _torch().musa.synchronize()
    lib = _library()
    null = ctypes.c_void_p()
    p = lambda name: _pointer(values[name])
    dp = lambda name: _pointer(dirs[name]) if ndirs else null
    op = lambda name: _pointer(outputs[name])
    dop = lambda name: _pointer(derivative_outputs[name]) if ndirs else null
    status = lib.ccblade_musa_relative_wind(
        ctypes.c_int(values["phi"].numel()),
        ctypes.c_int(ndirs),
        p("phi"), dp("phi"), p("a"), dp("a"), p("ap"), dp("ap"), p("vx"), dp("vx"),
        p("vy"), dp("vy"), p("pitch"), dp("pitch"), p("chord"), dp("chord"),
        p("theta"), dp("theta"), p("rho"), dp("rho"), p("mu"), dp("mu"),
        op("alpha"), dop("alpha"), op("W"), dop("W"), op("Re"), dop("Re"),
    )
    _status(status, "relative_wind")
    _torch().musa.synchronize()


def relative_wind(phi, a, ap, vx, vy, pitch, chord, theta, rho, mu, derivatives=None):
    """Evaluate the ``_bem.relativewind`` radial-station symbol on MUSA.

    ``derivatives`` is optional and maps any of ``phi``, ``a``, ``ap``,
    ``vx``, ``vy``, ``pitch``, ``chord``, ``theta``, ``rho`` and ``mu`` to
    directional tensors of shape ``(ndirs, n)``.  The return value is
    ``(values, derivs)`` where each mapping contains MUSA tensors.
    """

    torch = _torch()
    raw = {"phi": phi, "a": a, "ap": ap, "vx": vx, "vy": vy, "pitch": pitch,
           "chord": chord, "theta": theta, "rho": rho, "mu": mu}
    tensor = next((x for x in raw.values() if isinstance(x, torch.Tensor)), None)
    if tensor is None:
        raise TypeError("at least one input must be a MUSA tensor to establish device residency")
    tensor = _check_tensor("phi", tensor)
    n = tensor.numel()
    values = {name: _station(value, name, n, tensor.device) for name, value in raw.items()}
    names = list(raw)
    ndirs, dirs = _directions(derivatives, names, n, tensor.device)
    outputs = {name: torch.empty((n,), dtype=torch.float64, device=tensor.device) for name in ("alpha", "W", "Re")}
    derivative_outputs = {
        name: torch.empty((ndirs, n), dtype=torch.float64, device=tensor.device)
        for name in ("alpha", "W", "Re")
    }
    _relative_wind_call(values, dirs, outputs, derivative_outputs, ndirs)
    if not ndirs:
        derivative_outputs = {}
    return outputs, derivative_outputs


def _induction_call(values, dirs, outputs, derivative_outputs, ndirs, blades, use_cd, hub_loss, tip_loss, wake_rotation):
    _torch().musa.synchronize()
    lib = _library()
    null = ctypes.c_void_p()
    p = lambda name: _pointer(values[name])
    dp = lambda name: _pointer(dirs[name]) if ndirs else null
    op = lambda name: _pointer(outputs[name])
    dop = lambda name: _pointer(derivative_outputs[name]) if ndirs else null
    status = lib.ccblade_musa_induction_factors(
        ctypes.c_int(values["r"].numel()), ctypes.c_int(ndirs),
        p("r"), dp("r"), p("chord"), dp("chord"), p("rhub"), dp("rhub"),
        p("rtip"), dp("rtip"), p("phi"), dp("phi"), p("cl"), dp("cl"),
        p("cd"), dp("cd"), p("vx"), dp("vx"), p("vy"), dp("vy"),
        ctypes.c_int(blades), ctypes.c_int(bool(use_cd)), ctypes.c_int(bool(hub_loss)),
        ctypes.c_int(bool(tip_loss)), ctypes.c_int(bool(wake_rotation)),
        op("fzero"), dop("fzero"), op("a"), dop("a"), op("ap"), dop("ap"),
    )
    _status(status, "induction_factors")
    _torch().musa.synchronize()


def induction_factors(
    r, chord, rhub, rtip, phi, cl, cd, blades, vx, vy,
    use_cd=True, hub_loss=True, tip_loss=True, wake_rotation=True, derivatives=None
):
    """Evaluate the ``_bem.inductionfactors`` radial-station symbol on MUSA."""

    torch = _torch()
    raw = {"r": r, "chord": chord, "rhub": rhub, "rtip": rtip, "phi": phi,
           "cl": cl, "cd": cd, "vx": vx, "vy": vy}
    tensor = next((x for x in raw.values() if isinstance(x, torch.Tensor)), None)
    if tensor is None:
        raise TypeError("at least one input must be a MUSA tensor to establish device residency")
    tensor = _check_tensor("r", tensor)
    n = tensor.numel()
    values = {name: _station(value, name, n, tensor.device) for name, value in raw.items()}
    names = list(raw)
    ndirs, dirs = _directions(derivatives, names, n, tensor.device)
    outputs = {name: torch.empty((n,), dtype=torch.float64, device=tensor.device) for name in ("fzero", "a", "ap")}
    derivative_outputs = {
        name: torch.empty((ndirs, n), dtype=torch.float64, device=tensor.device)
        for name in ("fzero", "a", "ap")
    }
    _induction_call(values, dirs, outputs, derivative_outputs, ndirs, blades, use_cd, hub_loss, tip_loss, wake_rotation)
    if not ndirs:
        derivative_outputs = {}
    return outputs, derivative_outputs


# Names intentionally mirror NumPy/f2py's lower-cased Fortran symbols.
relativewind = relative_wind
inductionfactors = induction_factors


def radial_station(inputs, derivatives=None):
    """Run both production radial-station symbols for one shared workload.

    ``inputs`` is a mapping with the keys accepted by :func:`relative_wind`
    and :func:`induction_factors`, plus ``blades`` and the four boolean BEM
    options.  The result has ``relativewind`` and ``inductionfactors`` entries;
    each entry is the ``(values, derivatives)`` pair from the corresponding
    function.  This is useful for an end-to-end value/derivative oracle check.

    A flat ``derivatives`` mapping is shared by both symbols when their input
    directions are the same.  For independent direction sets, pass a nested
    mapping with ``relativewind`` and ``inductionfactors`` entries.
    """

    if not isinstance(inputs, Mapping):
        raise TypeError("inputs must be a mapping of radial-station arguments")
    required = {"r", "chord", "rhub", "rtip", "phi", "cl", "cd", "vx", "vy",
                "pitch", "theta", "rho", "mu", "a", "ap"}
    missing = required.difference(inputs)
    if missing:
        raise ValueError(f"radial_station inputs missing: {sorted(missing)}")
    # The two native symbols have different input sets, so their direction
    # counts need not match (for example, a caller may request one direction
    # per relative-wind input and one per induction input).  Filter a shared
    # mapping before normalization; otherwise ``_directions`` would infer the
    # first count and reject valid directions for the other entry point.
    if derivatives is None:
        relative_derivatives = None
        induction_derivatives = None
    elif isinstance(derivatives, Mapping):
        if "relativewind" in derivatives or "inductionfactors" in derivatives:
            relative_derivatives = derivatives.get("relativewind")
            induction_derivatives = derivatives.get("inductionfactors")
            if relative_derivatives is not None and not isinstance(relative_derivatives, Mapping):
                raise TypeError("derivatives['relativewind'] must be a mapping")
            if induction_derivatives is not None and not isinstance(induction_derivatives, Mapping):
                raise TypeError("derivatives['inductionfactors'] must be a mapping")
        else:
            relative_names = {
                "phi", "a", "ap", "vx", "vy", "pitch", "chord", "theta", "rho", "mu"
            }
            induction_names = {"r", "chord", "rhub", "rtip", "phi", "cl", "cd", "vx", "vy"}
            relative_derivatives = {
                name: value for name, value in derivatives.items() if name in relative_names
            }
            induction_derivatives = {
                name: value for name, value in derivatives.items() if name in induction_names
            }
            if not relative_derivatives and not induction_derivatives:
                raise ValueError("derivatives mapping must contain a supported input direction")
            # An empty subset means that this symbol was requested without
            # derivatives; ``None`` preserves the value-only return contract.
            relative_derivatives = relative_derivatives or None
            induction_derivatives = induction_derivatives or None
    else:
        relative_derivatives = derivatives
        induction_derivatives = derivatives

    relative = relative_wind(
        inputs["phi"], inputs["a"], inputs["ap"], inputs["vx"], inputs["vy"],
        inputs["pitch"], inputs["chord"], inputs["theta"], inputs["rho"], inputs["mu"],
        derivatives=relative_derivatives,
    )
    induction = induction_factors(
        inputs["r"], inputs["chord"], inputs["rhub"], inputs["rtip"], inputs["phi"],
        inputs["cl"], inputs["cd"], inputs["blades"], inputs["vx"], inputs["vy"],
        use_cd=inputs.get("use_cd", True), hub_loss=inputs.get("hub_loss", True),
        tip_loss=inputs.get("tip_loss", True), wake_rotation=inputs.get("wake_rotation", True),
        derivatives=induction_derivatives,
    )
    return {"relativewind": relative, "inductionfactors": induction}


__all__ = [
    "relative_wind", "relativewind", "induction_factors", "inductionfactors",
    "radial_station", "device_index",
]
