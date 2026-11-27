import numpy as np
import torch

from src import quantum_temporal as qt

N = 4
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.]).astype(complex)


def kron_at(op, q, n=N):
    mats = [I2] * n
    mats[q] = op
    out = np.array([[1.]])
    for m in mats:
        out = np.kron(out, m)
    return out


def ry(a):
    return np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]], dtype=complex)


def rz(b):
    return np.diag([np.exp(-1j * b / 2), np.exp(1j * b / 2)])


def cnot(control, target, n=N):
    dim = 2 ** n
    m = np.zeros((dim, dim))
    for i in range(dim):
        j = i ^ (1 << (n - 1 - target)) if (i >> (n - 1 - control)) & 1 else i
        m[j, i] = 1
    return m


def random_state(batch, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(batch, 2 ** N)) + 1j * rng.normal(size=(batch, 2 ** N))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_single_qubit_gate_matches_dense_matrix():
    state = random_state(3)
    alpha, beta = np.array([.3, 1.1, -.7]), np.array([.9, -.4, 2.])
    for q in range(N):
        out = qt.apply_single(torch.tensor(state, dtype=torch.complex64),
                              qt.rotation_zy(torch.tensor(alpha, dtype=torch.float32),
                                             torch.tensor(beta, dtype=torch.float32)), q, N).numpy()
        for i in range(3):
            expected = kron_at(rz(beta[i]) @ ry(alpha[i]), q) @ state[i]
            assert np.allclose(out[i], expected, atol=1e-5)


def test_shared_zyz_gate_matches_dense_matrix():
    phi, theta, omega = .4, -1.2, .8
    gate = qt.rotation_zyz(torch.tensor(phi), torch.tensor(theta), torch.tensor(omega))
    assert np.allclose(gate.numpy(), rz(omega) @ ry(theta) @ rz(phi), atol=1e-6)


def test_cnot_ring_permutation_matches_dense_circuit():
    state = random_state(2, 1)
    ring = np.eye(2 ** N)
    for c in range(N):
        ring = cnot(c, (c + 1) % N) @ ring
    permuted = torch.tensor(state, dtype=torch.complex64)[:, qt.cnot_ring_permutation(N)].numpy()
    assert np.allclose(permuted, state @ ring.T, atol=1e-6)


def test_pauli_expectations_match_dense_operators():
    state = random_state(3, 2)
    out = qt.pauli_expectations(torch.tensor(state, dtype=torch.complex64), N).numpy()
    for i in range(3):
        psi = state[i]
        for q in range(N):
            assert np.isclose(out[i, q], np.vdot(psi, kron_at(X, q) @ psi).real, atol=1e-5)
            assert np.isclose(out[i, N + q], np.vdot(psi, kron_at(Y, q) @ psi).real, atol=1e-5)
            assert np.isclose(out[i, 2 * N + q], np.vdot(psi, kron_at(Z, q) @ psi).real, atol=1e-5)
            zz = kron_at(Z, q) @ kron_at(Z, (q + 1) % N)
            assert np.isclose(out[i, 3 * N + q], np.vdot(psi, zz @ psi).real, atol=1e-5)


def test_memory_core_is_unitary_and_differentiable():
    torch.manual_seed(0)
    core = qt.QuantumMemoryCore(N, 2)
    angles = torch.randn(5, 2, 2, N, requires_grad=True)
    state = core.initial(5)
    for _ in range(3):
        state = core.step(state, angles)
    assert torch.allclose(state.abs().square().sum(1), torch.ones(5), atol=1e-5)
    core.readout(state).sum().backward()
    assert core.trainable.grad.abs().sum() > 0 and angles.grad.abs().sum() > 0


def test_encoder_returns_zero_rows_for_inactive_companies():
    from tests.test_temporal_residual import TemporalResidualTests
    from src import temporal_residual as tr
    from src.literature_winners import make_example

    cases = TemporalResidualTests().cases()
    graphs = tr.graph_sequence(cases, make_example(cases, 2020)['names'] + ['NEVER_ACTIVE'], 2020, 3)
    for core in ('quantum', 'classical'):
        out = qt.HybridCaseEncoder(core, 8, 3, 1)(graphs)
        inactive = ~torch.stack([g['company_x'][:, -1] > 0 for g in graphs]).any(0)
        assert out.shape[1] == 12 and torch.all(out[inactive] == 0) and inactive.any()


def test_real_split_path_matches_complex_reference_and_gradients():
    """The GPU-capable real/imaginary path must equal the complex circuit and readout."""
    torch.manual_seed(3)
    core = qt.QuantumMemoryCore(5, 2, device='cpu')
    angles = (torch.randn(6, 2, 2, 5) * 1.3).requires_grad_(True)
    state = core.initial(6)
    re, im = core.initial_real(6)
    for _ in range(3):
        state = core.step(state, angles)
        re, im = core.step_real(re, im, core.gates(angles))
    assert torch.allclose(torch.complex(re, im), state, atol=1e-5)
    real, ref = core.readout_real(re, im), core.readout(state)
    assert torch.allclose(real, ref, atol=1e-5)
    real.sum().backward()
    grad_real = (core.trainable.grad.clone(), angles.grad.clone())
    core.trainable.grad = None
    angles.grad = None
    ref.sum().backward()
    assert torch.allclose(core.trainable.grad, grad_real[0], atol=1e-4)
    assert torch.allclose(angles.grad, grad_real[1], atol=1e-4)
