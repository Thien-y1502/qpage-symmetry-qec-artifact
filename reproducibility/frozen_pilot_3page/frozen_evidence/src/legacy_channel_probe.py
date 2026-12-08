"""CCLM Gate 1: falsification tests on an ideal toy code migration.

This is NOT a full QEC experiment, a novel certificate, or QPU evidence.
Qubits use little-endian integer bit positions (q0 is the least significant bit).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np

N_DATA = 5
ADDR = 5
ENV = 6
REF = 7


def normalize(a: complex, b: complex) -> tuple[complex, complex]:
    n = math.sqrt(abs(a) ** 2 + abs(b) ** 2)
    if n <= 0:
        raise ValueError("Cannot normalize zero logical state")
    return a / n, b / n


def initial_code3(alpha=1 + 0j, beta=0 + 0j, with_reference=False) -> np.ndarray:
    """State encoded in |000>_3, |111>_3, with zero q3/q4, |+>_address.

    If with_reference, the state is Bell-like entangled with q7; alpha and
    beta parameters are unused, and each logical/reference branch has
    amplitude 1/sqrt(2) before the address |+> preparation.
    """
    n = 8 if with_reference else 7
    vec = np.zeros(1 << n, dtype=np.complex128)
    if with_reference:
        for a in (0, 1):
            vec[a << ADDR] += 0.5
            vec[7 | (a << ADDR) | (1 << REF)] += 0.5
    else:
        alpha, beta = normalize(alpha, beta)
        for a in (0, 1):
            vec[a << ADDR] += alpha / math.sqrt(2)
            vec[7 | (a << ADDR)] += beta / math.sqrt(2)
    assert np.isclose(np.vdot(vec, vec), 1.0)
    return vec


def cnot(vec: np.ndarray, control: int, target: int) -> np.ndarray:
    if control == target:
        raise ValueError("Control and target must be distinct")
    out = vec.copy()
    for i in range(len(vec)):
        if (i >> control) & 1 and not ((i >> target) & 1):
            j = i | (1 << target)
            out[i], out[j] = vec[j], vec[i]
    return out


def convert_3to5(vec: np.ndarray) -> np.ndarray:
    """An ideal logical isometry [[3,1,1]] -> [[5,1,1]] bit-flip repetition.

    The codes correct X errors only up to their respective radii.  The
    operation is NOT FT code conversion for arbitrary Pauli noise.
    """
    return cnot(cnot(vec, 0, 3), 0, 4)


def conditional_ry(vec: np.ndarray, theta: float, env: int = ENV) -> np.ndarray:
    """Controlled Ry(2*theta) between a quantum address and environment.

    Basis rule on target |0>: cos(theta)|0> + sin(theta)|1>.
    """
    if env == ADDR:
        raise ValueError("The address cannot also be the environment")
    result = vec.copy()
    c, s = math.cos(theta), math.sin(theta)
    for i in range(len(vec)):
        if (i >> ADDR) & 1 and not ((i >> env) & 1):
            j = i | (1 << env)
            result[i] = c * vec[i] - s * vec[j]
            result[j] = s * vec[i] + c * vec[j]
    return result


def reduced_density(vec: np.ndarray, keep: tuple[int, ...]) -> np.ndarray:
    """Compute partial trace of a pure state using tensor axis permutation."""
    n = int(round(math.log2(len(vec))))
    if 1 << n != len(vec) or len(set(keep)) != len(keep):
        raise ValueError("Invalid state size or duplicate qubits")
    if any(not 0 <= q < n for q in keep):
        raise ValueError("Invalid kept qubit")
    other = tuple(q for q in range(n) if q not in keep)
    tensor = vec.reshape((2,) * n, order="F")
    mat = np.transpose(tensor, axes=keep + other).reshape((1 << len(keep), -1), order="F")
    return mat @ mat.conj().T


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    delta = (rho - sigma + (rho - sigma).conj().T) / 2.0
    return 0.5 * float(np.sum(abs(np.linalg.eigvalsh(delta))))


def branch_data_density(vec: np.ndarray, branch: int) -> np.ndarray:
    post = vec.copy()
    for j in range(len(vec)):
        if ((j >> ADDR) & 1) != branch:
            post[j] = 0.0
    prob = float(np.vdot(post, post).real)
    if prob <= 0:
        raise ValueError("Impossible branch")
    post /= math.sqrt(prob)
    return reduced_density(post, tuple(range(N_DATA)))


def isometric_migration_check(alpha: complex, beta: complex, theta: float) -> dict:
    """Compare ideal 3->5 conversion with a path-labelled environment.

    The reduced address-data channel can fail even when the conditional
    data output for each classical branch is perfect.
    """
    psi0 = initial_code3(alpha, beta)
    ideal = convert_3to5(psi0)
    tagged = conditional_ry(ideal, theta)
    keep = tuple(range(N_DATA)) + (ADDR,)
    rho_ideal = reduced_density(ideal, keep)
    rho_tag = reduced_density(tagged, keep)
    measured = trace_distance(rho_tag, rho_ideal)
    expected = (1 - math.cos(theta)) / 2
    gamma = 2 * reduced_density(tagged, (ADDR,))[0, 1].real
    data0 = branch_data_density(tagged, 0)
    data1 = branch_data_density(tagged, 1)
    expected_data = branch_data_density(ideal, 0)
    per_branch_max_error = max(trace_distance(data0, expected_data), trace_distance(data1, expected_data))
    return {
        "theta_rad": theta,
        "gamma_env_overlap": math.cos(theta),
        "measured_address_x": gamma,
        "whole_input_trace_distance": measured,
        "analytic_whole_channel_half_diamond": expected,
        "branch_max_trace_distance": per_branch_max_error,
        "absolute_error": abs(measured - expected),
    }


def correlated_environment_counterexample(theta=math.pi / 3) -> dict:
    """Show why compositional gamma multiplication assumes fresh environments."""
    init = convert_3to5(initial_code3(1, 1))
    first = conditional_ry(init, theta, ENV)
    shared_reversed = conditional_ry(first, -theta, ENV)
    # Adding q7 in |0> to the clean seven-qubit state.
    initial8 = np.zeros(256, dtype=np.complex128)
    initial8[:128] = init
    independent = conditional_ry(conditional_ry(initial8, theta, ENV), -theta, REF)
    shared_x = 2 * reduced_density(shared_reversed, (ADDR,))[0, 1].real
    independent_x = 2 * reduced_density(independent, (ADDR,))[0, 1].real
    return {
        "angle": theta,
        "sequential_same_environment_address_x": shared_x,
        "sequential_fresh_environments_address_x": independent_x,
        "independent_product_prediction": math.cos(theta) ** 2,
        "shared_environment_invalidates_product_assumption": bool(abs(shared_x - math.cos(theta) ** 2) > 1e-4),
    }


def reference_entanglement_check(theta=math.pi / 2) -> dict:
    bell = initial_code3(with_reference=True)
    ideal = convert_3to5(bell)
    tagged = conditional_ry(ideal, theta)
    keep = tuple(range(N_DATA)) + (ADDR, REF)
    rho_ideal = reduced_density(ideal, keep)
    rho_tag = reduced_density(tagged, keep)
    return {
        "reference_qubit_included": True,
        "theta_rad": theta,
        "whole_with_reference_trace_distance": trace_distance(rho_tag, rho_ideal),
        "predicted_half_diamond": (1-math.cos(theta))/2,
    }




def conditional_x_on_mask(vec: np.ndarray, target: int, required: dict[int, int]) -> np.ndarray:
    """Reversible multi-control X; all controls distinct from the target."""
    if target in required:
        raise ValueError("Target may not be controlled")
    out = vec.copy()
    for i in range(len(vec)):
        if not ((i >> target) & 1) and all(((i >> c) & 1) == b for c, b in required.items()):
            j = i | (1 << target)
            out[i], out[j] = vec[j], vec[i]
    return out


def syndrome_record_counterexample() -> dict:
    """A branch-conditioned correctable X error reveals the address in syndrome.

    q0..q2: 3-qubit bit-flip repetition code, q3,q4: later 5-code extension
    q5: coherent address; q6: idle path marker; q7: untouched reference
    q8,q9: parity syndrome ancillas initially |00>.  Total 10 qubits.

    The syndrome record is not measured here.  Partial trace is used to
    model unavailable/unread environment records after correction.  An
    *actual* measured syndrome cannot be coherently erased by the
    ideal reversible step demonstrated as a counterfactual.
    """
    syn0, syn1 = 8, 9
    state = np.zeros(1 << 10, dtype=np.complex128)
    state[:(1 << 8)] = initial_code3(with_reference=True)
    ideal = convert_3to5(state)
    # Branch 1 experiences a correctable X error on q0 before transfer.
    fault = cnot(state, ADDR, 0)
    # Coherently extract stabilizer Z0 Z1 and Z1 Z2 parities.
    syndrome = cnot(cnot(cnot(cnot(fault, 0, syn0), 1, syn0), 1, syn1), 2, syn1)
    # Correct error q0 based solely on measured-syndrome *values* (1,0).
    corrected = conditional_x_on_mask(syndrome, 0, {syn0: 1, syn1: 0})
    encoded = convert_3to5(corrected)
    kept = tuple(range(N_DATA)) + (ADDR, REF)
    global_error = trace_distance(reduced_density(encoded, kept), reduced_density(ideal, kept))
    # q8 == address on this controlled-error construction. Coherent erasure
    # before measurement is a distinct physical primitive, not a free decoder.
    erased = cnot(encoded, ADDR, syn0)
    restored_error = trace_distance(reduced_density(erased, kept), reduced_density(ideal, kept))
    # All logical/reference output states remain perfect conditioned on
    # the classical value of the address, despite the global decoherence.
    branch_errors = []
    for a in (0, 1):
        def isolate(vec):
            v = vec.copy()
            for idx in range(len(v)):
                if ((idx >> ADDR) & 1) != a:
                    v[idx] = 0
            norm = math.sqrt(float(np.vdot(v,v).real))
            return v/norm
        branch_errors.append(trace_distance(
            reduced_density(isolate(encoded), tuple(range(N_DATA))+(REF,)),
            reduced_density(isolate(ideal), tuple(range(N_DATA))+(REF,)),
        ))
    return {
        "noise_model": "adversarial branch-conditioned correctable X before noiseless 3->5 conversion",
        "syndrome_model": "coherent Z0Z1 and Z1Z2 ancilla extraction, syndrome stored in quantum record",
        "decoder": "conditional X0 from syndrome (1,0)",
        "code_input": "3-qubit bit-flip repetition",
        "code_output": "5-qubit bit-flip repetition",
        "branch_logical_reference_errors": branch_errors,
        "address_data_reference_error_record_retained": global_error,
        "address_data_reference_error_coherently_erased_before_measurement": restored_error,
        "coherent_erasure_not_valid_for_irreversibly_measured_record": True,
    }


def smoke_assertions() -> dict:
    random = np.random.default_rng(16377)
    max_dif = 0.0
    max_branch = 0.0
    cases = 0
    for theta in np.linspace(0, math.pi / 2, 9):
        for _ in range(9):
            a, b = random.normal(size=2) + 1j * random.normal(size=2)
            r = isometric_migration_check(a, b, float(theta))
            max_dif = max(max_dif, r["absolute_error"])
            max_branch = max(max_branch, r["branch_max_trace_distance"])
            assert r["absolute_error"] < 1e-10, r
            assert r["branch_max_trace_distance"] < 1e-10, r
            assert abs(r["measured_address_x"] - math.cos(theta)) < 1e-10, r
            cases += 1
    for theta in (0.0, math.pi / 6, math.pi / 3, math.pi / 2):
        r = reference_entanglement_check(theta)
        assert abs(r["whole_with_reference_trace_distance"] - r["predicted_half_diamond"]) < 1e-10, r
    syndrome = syndrome_record_counterexample()
    assert all(x < 1e-10 for x in syndrome["branch_logical_reference_errors"])
    assert abs(syndrome["address_data_reference_error_record_retained"] - 0.5) < 1e-10
    assert syndrome["address_data_reference_error_coherently_erased_before_measurement"] < 1e-10
    correlated = correlated_environment_counterexample()
    assert abs(correlated["sequential_same_environment_address_x"] - 1) < 1e-10
    assert abs(correlated["sequential_fresh_environments_address_x"] - 0.25) < 1e-10
    # Confirm reversible 3->5->3 isometry with ancillas restored.
    v = initial_code3(0.3+0.2j, -0.4+0.1j, with_reference=False)
    assert np.allclose(convert_3to5(convert_3to5(v)), v, atol=1e-12)
    # Adversarial key assertion: classical branch channels both match, global one fails.
    tagged = isometric_migration_check(1, 1j, math.pi / 2)
    assert tagged["branch_max_trace_distance"] < 1e-10
    assert abs(tagged["whole_input_trace_distance"] - 0.5) < 1e-10
    return {
        "random_state_angle_checks": cases,
        "reference_checks": 4,
        "max_error_exact_dephasing_formula": max_dif,
        "max_branch_error": max_branch,
        "perfect_branch_but_wrong_global": True,
        "reference_entanglement_tested": True,
        "nonmarkovian_invalidates_naive_composition": True,
        "noise_free_code_isometry_only": True,
        "syndrome_which_path_counterexample": True,
    }


def produce_results(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    tests = smoke_assertions()
    theta_grid = np.linspace(0, math.pi/2, 13)
    records = [isometric_migration_check(1, 1j, float(t)) for t in theta_grid]
    with (output / "migration_coherence_probe.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    correlated = correlated_environment_counterexample()
    (output / "syndrome_record_counterexample.json").write_text(json.dumps(syndrome_record_counterexample(), indent=2), encoding="utf-8")
    (output / "correlated_vs_fresh_environment.json").write_text(json.dumps(correlated, indent=2), encoding="utf-8")
    result = {
        "type": "LOCAL_TOY_MODEL_ONLY",
        "physical_qpu_executed": False,
        "full_fault_tolerant_code_conversion_implemented": False,
        "novelty_proven": False,
        "gate_1_conclusion": "DIAGONAL_ONLY_CERTIFICATE_INSUFFICIENT; CCLM_COMPLETE_THEORY_UNRESOLVED",
        "test_summary": tests,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "artifact_description": "ideal 3-to-5 bit-flip-repetition embedding; syndrome/path environment is a diagnostic marker, not measured QEC correction",
    }
    (output / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
    (output / "sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(produce_results(args.out), indent=2))
