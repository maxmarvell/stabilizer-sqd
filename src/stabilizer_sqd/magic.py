"""Stabilizer Renyi entropy of a pure state via the Fast Walsh-Hadamard Transform.

For an n-qubit pure state |psi> with d = 2^n, the order-alpha stabilizer Renyi
entropy is

    M_alpha(psi) = (1 - alpha)^{-1} log_2 ( sum_P Xi_P^alpha ) - log_2 d,

where Xi_P = <psi|P|psi>^2 / d is a probability distribution over the d^2 Pauli
strings P (sum_P Xi_P = 1 by the purity sum rule, {P/sqrt d} being an
orthonormal Pauli basis). M_alpha vanishes on stabilizer states and is
otherwise a measure of non-stabilizerness ("magic").

Each Pauli is encoded as two n-bit masks (x, z): per qubit, (0,0)=I, (1,0)=X,
(0,1)=Z, (1,1)=Y. The action on a computational basis state is

    P_{x,z} |b> = i^{|x & z|} (-1)^{b . z} |b ^ x>,

so <psi|P_{x,z}|psi> = i^{|x & z|} sum_b (-1)^{b . z} conj(psi_{b^x}) psi_b.

FWHT algorithm (ported from HadaMAG.jl, https://github.com/bsc-quantic/HadaMAG.jl).
For each X-mask m in {0, ..., 2^n - 1}, build the real buffer

    f_m[i] = Re(c_i) + Im(c_i),   c_i = conj(psi_i) * psi_{i ^ m},

equivalent to f_m[i] = a_i (c+d) + b_i (d-c) with psi_i = a+ib, psi_{i^m} = c+id.
Apply the unnormalized FWHT W: W f_m (z) = sum_i (-1)^{z . i} f_m[i]. Then
[W f_m (z)]^2 = <psi|P_{m,z}|psi>^2 (the Re+Im combination cancels the
i^{|m & z|} phase modulo a global sign that is squared away). The full sum over
4^n Paulis takes 2^n outer iterations of an O(n * 2^n) FWHT, so O(n * 4^n)
total compared to O(8^n) for the direct sum.
"""

from typing import Union

import numpy as np
import qulacs

_StateLike = Union[np.ndarray, qulacs.QuantumState]

_I_POW = (1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j)


def _as_state_vector(state: _StateLike) -> np.ndarray:
    if isinstance(state, qulacs.QuantumState):
        return np.asarray(state.get_vector(), dtype=np.complex128)
    psi = np.ascontiguousarray(state, dtype=np.complex128)
    if psi.ndim != 1:
        raise ValueError(f"state must be a 1-D vector, got shape {psi.shape}")
    return psi


def _n_qubits(psi: np.ndarray) -> int:
    n_amp = psi.shape[0]
    if n_amp <= 0 or (n_amp & (n_amp - 1)) != 0:
        raise ValueError(f"state dim {n_amp} is not a positive power of 2")
    return int(n_amp).bit_length() - 1


def _parity_u64(a: np.ndarray) -> np.ndarray:
    """Element-wise popcount mod 2 of a uint64 array (numpy 1.x compatible)."""
    a = a ^ (a >> np.uint64(1))
    a = a ^ (a >> np.uint64(2))
    a = a ^ (a >> np.uint64(4))
    a = a ^ (a >> np.uint64(8))
    a = a ^ (a >> np.uint64(16))
    a = a ^ (a >> np.uint64(32))
    return (a & np.uint64(1)).astype(np.int64)


def pauli_expectation(psi: np.ndarray, x: int, z: int) -> float:
    """<psi|P_{x,z}|psi> for the Pauli encoded by bit masks (x, z).

    Hermitian Pauli implies a real result; the imaginary part of the complex
    accumulator is discarded as round-off.
    """
    n_amp = psi.shape[0]
    b = np.arange(n_amp, dtype=np.uint64)
    flipped = (b ^ np.uint64(x)).astype(np.intp)
    sign = 1.0 - 2.0 * _parity_u64(b & np.uint64(z)).astype(np.float64)
    inner = np.vdot(psi[flipped], psi * sign)
    phase = _I_POW[(int(x & z).bit_count()) & 3]
    return float(np.real(phase * inner))


def _fwht_inplace(a: np.ndarray) -> None:
    """Unnormalized in-place Walsh-Hadamard transform on a length-2^n float array.

    W a (s) = sum_x (-1)^{s . x} a(x). Cost O(n * 2^n) via the standard butterfly.
    """
    n = a.shape[0]
    h = 1
    while h < n:
        view = a.reshape(-1, 2 * h)
        upper = view[:, :h].copy()
        lower = view[:, h:]
        view[:, :h] = upper + lower
        view[:, h:] = upper - lower
        h <<= 1


def _pauli_expectations_for_xmask(
    real_psi: np.ndarray,
    imag_psi: np.ndarray,
    tmp1: np.ndarray,
    tmp2: np.ndarray,
    x_mask: int,
    out: np.ndarray,
) -> None:
    """Fill `out` so out[z] = +/- <psi|P_{x_mask, z}|psi> for all z in O(n * 2^n).

    tmp1 = real_psi + imag_psi, tmp2 = imag_psi - real_psi (precomputed once).
    For x_mask = 0 the construction reduces to out[i] = |psi_i|^2, whose FWHT
    is the all-Z Pauli expectation vector.
    """
    dim = real_psi.shape[0]
    idx = np.arange(dim, dtype=np.int64) ^ np.int64(x_mask)
    np.multiply(real_psi, tmp1[idx], out=out)
    out += imag_psi * tmp2[idx]
    _fwht_inplace(out)


def _sre_from_pauli_sum(log2_pauli_power_sum: float, alpha: float, n_qubits: int) -> float:
    """Map log2 (sum_P <P>^{2 alpha}) -> M_alpha."""
    # sum_P Xi_P^alpha = sum_P <P>^{2 alpha} / d^alpha,  d = 2^n
    return (log2_pauli_power_sum - alpha * n_qubits) / (1.0 - alpha) - n_qubits


def stabilizer_renyi_entropy(state: _StateLike, alpha: float = 2.0) -> float:
    """Exact M_alpha by the FWHT sweep: O(n * 4^n) time, O(2^n) memory.

    Iterates 2^n outer X-masks and applies one FWHT per mask to obtain all 2^n
    Z-mask expectations at once. Tractable up to ~16-18 qubits in pure
    Python+NumPy depending on alpha and patience. alpha must be a positive real
    not equal to 1.
    """
    if alpha <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if alpha == 1.0:
        raise NotImplementedError("alpha == 1 (Shannon limit) not implemented")

    psi = _as_state_vector(state)
    n_qubits = _n_qubits(psi)
    dim = 1 << n_qubits
    exponent = 2.0 * alpha

    real_psi = np.ascontiguousarray(psi.real, dtype=np.float64)
    imag_psi = np.ascontiguousarray(psi.imag, dtype=np.float64)
    tmp1 = real_psi + imag_psi
    tmp2 = imag_psi - real_psi
    buf = np.empty(dim, dtype=np.float64)

    pauli_power_sum = 0.0
    for x_mask in range(dim):
        _pauli_expectations_for_xmask(real_psi, imag_psi, tmp1, tmp2, x_mask, buf)
        if exponent == 4.0:
            buf_sq = buf * buf
            pauli_power_sum += float(np.dot(buf_sq, buf_sq))
        else:
            pauli_power_sum += float(np.sum(np.abs(buf) ** exponent))

    return _sre_from_pauli_sum(float(np.log2(pauli_power_sum)), alpha, n_qubits)


def stabilizer_renyi_entropy_mc(
    state: _StateLike,
    alpha: float = 2.0,
    n_samples: int = 1000,
    seed: int | None = None,
) -> float:
    """Uniform-Pauli Monte Carlo estimate of M_alpha. Cost O(n_samples * 2^n).

    Samples n_samples Pauli masks (x, z) independently and uniformly from the
    4^n strings and estimates sum_P <P>^{2 alpha} as 4^n * mean(<P>^{2 alpha}).
    Standard error scales as 1/sqrt(n_samples) times the coefficient of
    variation of <P>^{2 alpha} under the uniform measure - poor for highly
    magical states where the Pauli weight is concentrated. HadaMAG.jl's MC
    routine uses Metropolis sampling and thermodynamic integration; that's
    sample-efficient but considerably more code, not ported here.
    """
    if alpha <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if alpha == 1.0:
        raise NotImplementedError("alpha == 1 (Shannon limit) not implemented")
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")

    psi = _as_state_vector(state)
    n_qubits = _n_qubits(psi)
    exponent = 2.0 * alpha
    rng = np.random.default_rng(seed)
    high = 1 << n_qubits
    xs = rng.integers(0, high, size=n_samples, endpoint=False, dtype=np.int64)
    zs = rng.integers(0, high, size=n_samples, endpoint=False, dtype=np.int64)

    acc = 0.0
    for x, z in zip(xs.tolist(), zs.tolist()):
        e = pauli_expectation(psi, x, z)
        acc += abs(e) ** exponent
    mean_power = acc / n_samples

    # sum_P <P>^{2 alpha} = 4^n * mean_power  =>  log2 = 2n + log2 mean_power
    log2_sum = 2.0 * n_qubits + float(np.log2(mean_power))
    return _sre_from_pauli_sum(log2_sum, alpha, n_qubits)
