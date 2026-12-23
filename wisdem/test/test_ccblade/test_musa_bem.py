"""Focused value/derivative test for the opt-in CCBlade MUSA slice.

The test is intentionally opt-in: the regular CPU WISDEM suite does not
require torch-musa.  When ``WISDEM_CCBlade_MUSA_LIB`` is set, no gate is
skipped—the live S5000 run, the independent Fortran oracle, and the frozen
baseline hashes are all required.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest


_ROOT = Path(__file__).resolve().parents[3]
_OUTPUT_ROOT = Path("/outputs")
_BASELINE_SOURCE_SHA256 = "4e2f17a273b715dbc03177ac16380de28b08314c9f63beeefa1c8156dd584fe8"
_BASELINE_HASHES = {
    "relative.values": "aa780a05359c93a7491bcfe3f8516df211617a14d41e0e92a57e36bf58ab7adb",
    "relative.derivatives": "a63e02d8e3e9ea5798755d2ff62ef23d696917a653a76baf87baf3efa46179dd",
    "induction.values": "7299945a1cd64f9fe2c20dfa320584e2f3fd230c3db080008741c59cff41d042",
    "induction.derivatives": "c88d1cd2dea79573b1c4f3c6b28749f437eedb1e33e7116482ba14f2aff3030e",
}


def _load_extension(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load extension {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cpu_extension():
    configured = os.environ.get("WISDEM_CCBLADE_CPU_LIB")
    candidates = [Path(configured)] if configured else []
    candidates.extend(_OUTPUT_ROOT.glob("wisdem-*/install/**/_bem*.so"))
    for candidate in candidates:
        if candidate.is_file():
            # f2py embeds PyInit__bem in the extension, so the loader name
            # must remain _bem even though this module is used solely as the
            # independent CPU oracle.
            return _load_extension(candidate, "_bem")
    pytest.fail("WISDEM_CCBLADE_CPU_LIB is not set and no built Fortran _bem extension was found")


def _musa_bridge():
    path = _ROOT / "wisdem" / "ccblade" / "musa.py"
    return _load_extension(path, "ccblade_musa_bridge")


def _workload():
    n = 17
    r = np.linspace(2.5, 60.0, n)
    chord = np.linspace(4.0, 1.5, n)
    phi = np.linspace(0.2, 1.1, n)
    a = np.linspace(0.1, 0.4, n)
    ap = np.linspace(0.02, 0.12, n)
    vx = np.linspace(7.0, 13.0, n)
    vy = np.linspace(35.0, 75.0, n)
    pitch = np.linspace(-0.03, 0.05, n)
    theta = np.linspace(0.2, 0.02, n)
    cl = np.linspace(0.4, 1.15, n)
    cd = np.linspace(0.01, 0.08, n)

    relative_names = ("phi", "a", "ap", "vx", "vy", "pitch", "chord", "theta")
    relative_directions = {name: np.zeros((len(relative_names), n)) for name in relative_names}
    for index, name in enumerate(relative_names):
        relative_directions[name][index, :] = 1.0

    induction_names = ("r", "chord", "rhub", "rtip", "phi", "cl", "cd", "vx", "vy")
    induction_directions = {name: np.zeros((len(induction_names), n)) for name in induction_names}
    for index, name in enumerate(induction_names):
        induction_directions[name][index, :] = 1.0

    return {
        "r": r,
        "chord": chord,
        "rhub": np.full(n, 1.5),
        "rtip": np.full(n, 63.0),
        "phi": phi,
        "a": a,
        "ap": ap,
        "vx": vx,
        "vy": vy,
        "pitch": pitch,
        "theta": theta,
        "rho": 1.225,
        "mu": 1.81206e-5,
        "cl": cl,
        "cd": cd,
        "blades": 3,
        "relative_directions": relative_directions,
        "induction_directions": induction_directions,
    }


def _representative_workload(n, boundary=False):
    """Build a deterministic vector workload for the live matrix gate."""

    t = np.linspace(0.0, 1.0, n)
    if boundary:
        # Stay just clear of the singular endpoints while exercising the
        # negative/positive phi paths, the |a|/|ap| branch limits, and both
        # near-hub and near-tip Prandtl factors.
        phi = np.array([0.05, 0.3, 1.2, 2.8, 3.09] * ((n + 4) // 5))[:n]
        a = np.array([-10.0, 0.0, 10.0, -10.000001, 10.000001] * ((n + 4) // 5))[:n]
        ap = np.array([-10.0, 0.0, 10.0, -10.000001, 10.000001] * ((n + 4) // 5))[:n]
        vx = np.linspace(1.0e-3, 20.0, n)
        vy = np.linspace(1.0e-3, 60.0, n)
        r = np.linspace(1.500001, 62.9999, n)
    else:
        phi = 0.2 + 0.9 * t
        a = 0.1 + 0.3 * t
        ap = 0.02 + 0.1 * t
        vx = 7.0 + 6.0 * t
        vy = 35.0 + 40.0 * t
        r = 2.5 + 57.5 * t

    chord = 4.0 - 2.5 * t
    cl = 0.4 + 0.75 * t
    cd = 0.01 + 0.07 * t
    names = ("phi", "a", "ap", "vx", "vy", "pitch", "chord", "theta")
    relative_directions = {name: np.zeros((len(names), n)) for name in names}
    for index, name in enumerate(names):
        relative_directions[name][index, :] = 1.0
    names = ("r", "chord", "rhub", "rtip", "phi", "cl", "cd", "vx", "vy")
    induction_directions = {name: np.zeros((len(names), n)) for name in names}
    for index, name in enumerate(names):
        induction_directions[name][index, :] = 1.0

    return {
        "r": r,
        "chord": chord,
        "rhub": np.full(n, 1.5),
        "rtip": np.full(n, 63.0),
        "phi": phi,
        "a": a,
        "ap": ap,
        "vx": vx,
        "vy": vy,
        "pitch": -0.03 + 0.08 * t,
        "theta": 0.2 - 0.18 * t,
        "rho": 1.225,
        "mu": 1.81206e-5,
        "cl": cl,
        "cd": cd,
        "blades": 3,
        "relative_directions": relative_directions,
        "induction_directions": induction_directions,
    }


def _hash(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def _cpu_oracle(bem, data):
    n = data["r"].size
    nr = len(data["relative_directions"]["phi"])
    ni = len(data["induction_directions"]["r"])
    relative_values = np.empty((3, n))
    relative_derivatives = np.empty((3, nr, n))
    induction_values = np.empty((3, n))
    induction_derivatives = np.empty((3, ni, n))

    for i in range(n):
        relative_values[:, i] = bem.relativewind(
            data["phi"][i], data["a"][i], data["ap"][i], data["vx"][i], data["vy"][i],
            data["pitch"][i], data["chord"][i], data["theta"][i], data["rho"], data["mu"]
        )
        result = bem.relativewind_dv(
            data["phi"][i], data["relative_directions"]["phi"][:, i], data["a"][i],
            data["relative_directions"]["a"][:, i], data["ap"][i], data["relative_directions"]["ap"][:, i],
            data["vx"][i], data["relative_directions"]["vx"][:, i], data["vy"][i],
            data["relative_directions"]["vy"][:, i], data["pitch"][i], data["relative_directions"]["pitch"][:, i],
            data["chord"][i], data["relative_directions"]["chord"][:, i], data["theta"][i],
            data["relative_directions"]["theta"][:, i], data["rho"], data["mu"]
        )
        relative_derivatives[:, :, i] = np.stack((result[1], result[3], result[5]))

        induction_values[:, i] = bem.inductionfactors(
            data["r"][i], data["chord"][i], data["rhub"][i], data["rtip"][i], data["phi"][i],
            data["cl"][i], data["cd"][i], data["blades"], data["vx"][i], data["vy"][i], 1, 1, 1, 1
        )
        result = bem.inductionfactors_dv(
            data["r"][i], data["induction_directions"]["r"][:, i], data["chord"][i],
            data["induction_directions"]["chord"][:, i], data["rhub"][i], data["induction_directions"]["rhub"][:, i],
            data["rtip"][i], data["induction_directions"]["rtip"][:, i], data["phi"][i],
            data["induction_directions"]["phi"][:, i], data["cl"][i], data["induction_directions"]["cl"][:, i],
            data["cd"][i], data["induction_directions"]["cd"][:, i], data["blades"], data["vx"][i],
            data["induction_directions"]["vx"][:, i], data["vy"][i], data["induction_directions"]["vy"][:, i],
            1, 1, 1, 1
        )
        induction_derivatives[:, :, i] = np.stack((result[1], result[3], result[5]))

    arrays = {
        "relative.values": relative_values,
        "relative.derivatives": relative_derivatives,
        "induction.values": induction_values,
        "induction.derivatives": induction_derivatives,
    }
    return arrays


def _as_tensors(torch, data, names, device):
    return {name: torch.tensor(data[name], dtype=torch.float64, device=device) for name in names}


@pytest.mark.skipif(not os.environ.get("WISDEM_CCBlade_MUSA_LIB"), reason="set WISDEM_CCBlade_MUSA_LIB for the live MUSA gate")
def test_radial_station_musa_matches_frozen_fortran_oracle():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    bem = _cpu_extension()
    bridge = _musa_bridge()
    data = _workload()
    assert hashlib.sha256((_ROOT / "wisdem" / "ccblade" / "src" / "bem.f90").read_bytes()).hexdigest() == _BASELINE_SOURCE_SHA256

    oracle = _cpu_oracle(bem, data)
    for name, expected in _BASELINE_HASHES.items():
        assert _hash(oracle[name]) == expected, name

    device = torch.device("musa")
    assert torch.musa.is_available()
    assert torch.musa.device_count() >= 1
    assert "S5000" in torch.musa.get_device_name()
    assert tuple(torch.musa.get_device_capability()) == (3, 1)

    relative_names = ("phi", "a", "ap", "vx", "vy", "pitch", "chord", "theta")
    relative_inputs = _as_tensors(torch, data, relative_names, device)
    relative_inputs.update(rho=data["rho"], mu=data["mu"])
    relative_directions = _as_tensors(torch, data["relative_directions"], relative_names, device)
    musa_relative, musa_relative_d = bridge.relative_wind(
        **relative_inputs, derivatives=relative_directions
    )

    induction_names = ("r", "chord", "rhub", "rtip", "phi", "cl", "cd", "vx", "vy")
    induction_inputs = _as_tensors(torch, data, induction_names, device)
    induction_directions = _as_tensors(torch, data["induction_directions"], induction_names, device)
    musa_induction, musa_induction_d = bridge.induction_factors(
        **induction_inputs, blades=data["blades"], derivatives=induction_directions
    )

    for key, index in (("alpha", 0), ("W", 1), ("Re", 2)):
        assert musa_relative[key].device.type == "musa"
        np.testing.assert_allclose(musa_relative[key].cpu().numpy(), oracle["relative.values"][index], rtol=2e-12, atol=2e-11)
        np.testing.assert_allclose(musa_relative_d[key].cpu().numpy(), oracle["relative.derivatives"][index], rtol=2e-12, atol=2e-11)
    for key, index in (("fzero", 0), ("a", 1), ("ap", 2)):
        assert musa_induction[key].device.type == "musa"
        np.testing.assert_allclose(musa_induction[key].cpu().numpy(), oracle["induction.values"][index], rtol=2e-12, atol=2e-11)
        np.testing.assert_allclose(musa_induction_d[key].cpu().numpy(), oracle["induction.derivatives"][index], rtol=2e-12, atol=2e-11)

    torch.musa.synchronize()
    assert bridge._library().ccblade_musa_device() == torch.musa.current_device()


def test_musa_bridge_rejects_cpu_fallback():
    bridge = _musa_bridge()
    torch = pytest.importorskip("torch")
    cpu = torch.zeros(1, dtype=torch.float64)
    with pytest.raises(ValueError, match="CPU fallback is disabled"):
        bridge.relative_wind(cpu, 0.2, 0.1, 8.0, 50.0, 0.0, 3.0, 0.1, 1.225, 1.8e-5)


@pytest.mark.skipif(not os.environ.get("WISDEM_CCBlade_MUSA_LIB"), reason="set WISDEM_CCBlade_MUSA_LIB for the live MUSA gate")
def test_representative_ccblade_entrypoint_matrix():
    """Exercise production radial-station entry points on three workloads."""

    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_musa")
    bem = _cpu_extension()
    bridge = _musa_bridge()
    device = torch.device("musa")
    assert torch.musa.is_available()
    assert "S5000" in torch.musa.get_device_name()
    assert tuple(torch.musa.get_device_capability()) == (3, 1)

    cases = (
        ("nominal", _workload()),
        ("vectorized", _representative_workload(33)),
        ("boundary", _representative_workload(9, boundary=True)),
    )
    checks = 0
    for label, data in cases:
        oracle = _cpu_oracle(bem, data)
        relative_names = ("phi", "a", "ap", "vx", "vy", "pitch", "chord", "theta")
        induction_names = ("r", "chord", "rhub", "rtip", "phi", "cl", "cd", "vx", "vy")
        inputs = {
            name: torch.tensor(data[name], dtype=torch.float64, device=device)
            for name in set(relative_names) | set(induction_names)
        }
        inputs.update(
            rho=data["rho"], mu=data["mu"], blades=data["blades"],
            use_cd=True, hub_loss=True, tip_loss=True, wake_rotation=True,
        )
        directions = {
            "relativewind": _as_tensors(torch, data["relative_directions"], relative_names, device),
            "inductionfactors": _as_tensors(torch, data["induction_directions"], induction_names, device),
        }
        result = bridge.radial_station(inputs, derivatives=directions)

        for key, index in (("alpha", 0), ("W", 1), ("Re", 2)):
            values, derivs = result["relativewind"]
            assert values[key].device.type == "musa", label
            np.testing.assert_allclose(values[key].cpu().numpy(), oracle["relative.values"][index], rtol=2e-12, atol=2e-11)
            np.testing.assert_allclose(derivs[key].cpu().numpy(), oracle["relative.derivatives"][index], rtol=2e-12, atol=2e-11)
            checks += 2
        for key, index in (("fzero", 0), ("a", 1), ("ap", 2)):
            values, derivs = result["inductionfactors"]
            assert values[key].device.type == "musa", label
            np.testing.assert_allclose(values[key].cpu().numpy(), oracle["induction.values"][index], rtol=2e-12, atol=2e-11)
            np.testing.assert_allclose(derivs[key].cpu().numpy(), oracle["induction.derivatives"][index], rtol=2e-12, atol=2e-11)
            checks += 2

    # Six value/derivative output pairs per case are checked above.  The
    # native entry point and the inherited logical device are part of the gate.
    assert checks == 36
    torch.musa.synchronize()
    assert bridge.device_index() == torch.musa.current_device()
