"""Quantum temporal graph encoder for any-pair link prediction.

Design (hybrid, simulated exactly; no quantum library needed):

1. **Graph step (classical, same as the Temporal Graph Neural Network).** For every
   year in the history window, company-case-sector message passing produces a
   message vector per company.
2. **Temporal memory (quantum).** Each company owns an ``n_qubits`` register whose
   *statevector* is the memory. Every year a data-re-uploading circuit acts on it:
   the company's message is turned into RY/RZ angles, followed by trainable
   single-qubit rotations and a CNOT ring, repeated for ``layers`` layers. The
   unitary evolution replaces the Gated Recurrent Unit.
3. **Readout.** Pauli expectations <X>, <Y>, <Z> per qubit plus nearest-neighbour
   <ZZ> correlations (4 * n_qubits numbers per company). The pair decoder then
   consumes them exactly as it consumes classical company embeddings, so scoring
   all eligible pairs stays cheap: the circuit runs once per company, not per pair.

``HybridCaseEncoder(core='classical')`` is the matched control: identical message
passing and readout width, with a Gated Recurrent Unit in place of the circuit.
"""
import os

import torch
from torch import nn
from torch.nn import functional as F

from src.temporal_residual import NODE_INPUTS


# ---------------------------------------------------------------- simulator

def _bit(n_qubits, qubit):
    """Bit value of ``qubit`` for each basis index (qubit 0 is the most significant bit)."""
    index = torch.arange(2 ** n_qubits)
    return (index >> (n_qubits - 1 - qubit)) & 1


def cnot_ring_permutation(n_qubits):
    """Index permutation applying CNOT(0,1), CNOT(1,2), ..., CNOT(n-1,0) in that order."""
    index = torch.arange(2 ** n_qubits)
    # permutation[i] = source index whose amplitude lands at i.
    # A gate sequence g1 then g2 maps state s -> g2(g1(s)); build by tracking basis states.
    destination = index.clone()
    for control in range(n_qubits):
        target = (control + 1) % n_qubits
        c = (destination >> (n_qubits - 1 - control)) & 1
        destination = destination ^ (c << (n_qubits - 1 - target))
    source = torch.empty_like(destination)
    source[destination] = index
    return source


def apply_single(state, gate, qubit, n_qubits):
    """Apply a 2x2 gate to ``qubit``. ``gate`` is (2, 2) shared or (batch, 2, 2) per sample."""
    batch = state.shape[0]
    view = state.reshape(batch, 2 ** qubit, 2, 2 ** (n_qubits - qubit - 1))
    if gate.dim() == 2:
        out = torch.einsum('ij,najb->naib', gate, view)
    else:
        out = torch.einsum('nij,najb->naib', gate, view)
    return out.reshape(batch, -1)


def rotation_zy(alpha, beta):
    """RZ(beta) @ RY(alpha), per sample (alpha, beta have shape (batch,)). Returns (batch, 2, 2)."""
    c, s = torch.cos(alpha / 2), torch.sin(alpha / 2)
    lo, hi = torch.polar(torch.ones_like(beta), -beta / 2), torch.polar(torch.ones_like(beta), beta / 2)
    return torch.stack([torch.stack([lo * c, -lo * s], -1), torch.stack([hi * s, hi * c], -1)], -2)


def rotation_zyz(phi, theta, omega):
    """RZ(omega) @ RY(theta) @ RZ(phi) for broadcastable angle tensors. Returns (..., 2, 2)."""
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    e = lambda x: torch.polar(torch.ones_like(x), x)
    a = e(-(phi + omega) / 2) * c
    b = -e(-(omega - phi) / 2) * s
    cc = e((omega - phi) / 2) * s
    d = e((phi + omega) / 2) * c
    return torch.stack([torch.stack([a, b], -1), torch.stack([cc, d], -1)], -2)


def pauli_expectations(state, n_qubits):
    """Return (batch, 4 * n_qubits): <X>, <Y>, <Z> per qubit then <Z_q Z_{q+1}> around the ring."""
    probability = state.real.square() + state.imag.square()
    index = torch.arange(2 ** n_qubits)
    bits = torch.stack([_bit(n_qubits, q) for q in range(n_qubits)])
    sign = (1 - 2 * bits).to(probability.dtype)                      # (q, dim)
    z = probability @ sign.T
    zz = probability @ (sign * sign.roll(-1, 0)).T
    xs, ys = [], []
    for q in range(n_qubits):
        flipped = state[:, index ^ (1 << (n_qubits - 1 - q))]
        overlap = state.conj() * flipped
        xs.append(overlap.real.sum(1))
        # Y|b> = i(-1)^b |b xor 1>, so the amplitude picked up at index i is -i for bit 0 and +i for bit 1.
        phase = torch.where(bits[q] == 0, -1j, 1j).to(state.dtype)
        ys.append((state.conj() * phase * flipped).real.sum(1))
    return torch.cat([torch.stack(xs, 1), torch.stack(ys, 1), z, zz], 1)


class QuantumMemoryCore(nn.Module):
    """Data-re-uploading circuit that carries a per-company statevector across years."""

    def __init__(self, n_qubits=6, layers=2, seed_scale=.5, device=None):
        super().__init__()
        self.n_qubits, self.layers = n_qubits, layers
        # Statevector arithmetic runs on this device (set QUANTUM_DEVICE=mps for the Apple GPU).
        self.device = torch.device(device or os.environ.get('QUANTUM_DEVICE', 'cpu'))
        self._tables = None
        self.trainable = nn.Parameter(seed_scale * (2 * torch.rand(layers, n_qubits, 3) - 1) * torch.pi)
        self.register_buffer('ring', cnot_ring_permutation(n_qubits), persistent=False)

    @property
    def angle_inputs(self):
        return self.layers * 2 * self.n_qubits

    def initial(self, count, device=None):
        state = torch.zeros(count, 2 ** self.n_qubits, dtype=torch.complex64, device=device)
        state[:, 0] = 1
        return state

    def step(self, state, angles):
        """angles: (batch, layers, 2, n_qubits) data angles for this year."""
        for layer in range(self.layers):
            shared = rotation_zyz(*self.trainable[layer].unbind(-1))          # (n_qubits, 2, 2)
            for q in range(self.n_qubits):
                # Fuse the data rotation and the trainable rotation into one 2x2 gate (half the state passes).
                fused = shared[q] @ rotation_zy(angles[:, layer, 0, q], angles[:, layer, 1, q])
                state = apply_single(state, fused, q, self.n_qubits)
            state = state[:, self.ring]
        return state

    def readout(self, state):
        return pauli_expectations(state, self.n_qubits)

    # ---- real/imaginary-split path: same circuit, no complex dtype, so it runs on the GPU ----

    def initial_real(self, count):
        re = torch.zeros(count, 2 ** self.n_qubits, device=self.device)
        re[:, 0] = 1
        return re, torch.zeros_like(re)

    def gates(self, angles):
        """Fused per-company 2x2 gates for every layer and qubit, as (real, imaginary) on the device.

        Built in complex on the CPU (small: companies x layers x qubits x 2 x 2), then split."""
        shared = rotation_zyz(*self.trainable.unbind(-1))                       # (layers, qubits, 2, 2)
        fused = shared @ rotation_zy(angles[:, :, 0, :], angles[:, :, 1, :])    # (companies, layers, qubits, 2, 2)
        return fused.real.to(self.device), fused.imag.to(self.device)

    def step_real(self, re, im, gates):
        gr, gi = gates
        n, count = self.n_qubits, re.shape[0]
        ring = self.ring.to(self.device)
        for layer in range(self.layers):
            for q in range(n):
                shape = (count, 2 ** q, 2, 2 ** (n - q - 1))
                vr, vi = re.reshape(shape), im.reshape(shape)
                r0, r1, i0, i1 = vr[:, :, 0], vr[:, :, 1], vi[:, :, 0], vi[:, :, 1]
                a, b = gr[:, layer, q], gi[:, layer, q]                           # (count, 2, 2)
                e = lambda m, k, l: m[:, k, l].reshape(-1, 1, 1)
                new_r0 = e(a, 0, 0) * r0 - e(b, 0, 0) * i0 + e(a, 0, 1) * r1 - e(b, 0, 1) * i1
                new_i0 = e(a, 0, 0) * i0 + e(b, 0, 0) * r0 + e(a, 0, 1) * i1 + e(b, 0, 1) * r1
                new_r1 = e(a, 1, 0) * r0 - e(b, 1, 0) * i0 + e(a, 1, 1) * r1 - e(b, 1, 1) * i1
                new_i1 = e(a, 1, 0) * i0 + e(b, 1, 0) * r0 + e(a, 1, 1) * i1 + e(b, 1, 1) * r1
                re = torch.stack([new_r0, new_r1], 2).reshape(count, -1)
                im = torch.stack([new_i0, new_i1], 2).reshape(count, -1)
            re, im = re[:, ring], im[:, ring]
        return re, im

    def readout_real(self, re, im):
        """Same 4 * n_qubits Pauli expectations as ``pauli_expectations``, returned on the CPU."""
        n = self.n_qubits
        if self._tables is None:
            index = torch.arange(2 ** n)
            bits = torch.stack([_bit(n, q) for q in range(n)])
            flips = torch.stack([index ^ (1 << (n - 1 - q)) for q in range(n)])
            sign = (1 - 2 * bits).float()
            self._tables = tuple(t.to(self.device) for t in (sign, flips))
        sign, flips = self._tables
        probability = re.square() + im.square()
        z = probability @ sign.T
        zz = probability @ (sign * sign.roll(-1, 0)).T
        xs, ys = [], []
        for q in range(n):
            rf, i_f = re[:, flips[q]], im[:, flips[q]]
            xs.append((re * rf + im * i_f).sum(1))
            ys.append(((re * i_f - im * rf) * sign[q]).sum(1))
        return torch.cat([torch.stack(xs, 1), torch.stack(ys, 1), z, zz], 1).cpu()


class HybridCaseEncoder(nn.Module):
    """Company-case-sector message passing with a quantum or matched classical memory."""

    def __init__(self, core='quantum', hidden=16, n_qubits=6, layers=2):
        super().__init__()
        self.core_kind, self.hidden, self.n_qubits, self.layers = core, hidden, n_qubits, layers
        self.out_dim = 4 * n_qubits
        self.company_input = nn.Linear(NODE_INPUTS, hidden)
        self.case_input, self.sector_input = nn.Linear(NODE_INPUTS, hidden), nn.Linear(NODE_INPUTS, hidden)
        self.company_to_case, self.case_to_sector = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.sector_to_case, self.case_to_company = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        if core == 'quantum':
            self.memory = QuantumMemoryCore(n_qubits, layers)
            self.to_angles = nn.Linear(hidden, self.memory.angle_inputs)
        elif core == 'classical':
            self.to_angles = nn.Linear(hidden, self.out_dim)
            self.recurrent = nn.GRUCell(self.out_dim, self.out_dim)
        else:
            raise ValueError(core)

    def messages(self, g, active, n):
        company = F.relu(self.company_input(g['company_x'][active]))
        all_company = company.new_zeros((n, self.hidden))
        all_company[active] = company
        case = F.relu(self.case_input(g['case_x']) + self.company_to_case(torch.sparse.mm(g['case_company'], all_company)))
        sector = F.relu(self.sector_input(g['sector_x']) + self.case_to_sector(torch.sparse.mm(g['sector_case'], case)))
        case = F.relu(case + self.sector_to_case(torch.sparse.mm(g['case_sector'], sector)))
        return F.relu(company + self.case_to_company(torch.sparse.mm(g['company_case'], case)[active]))

    def forward(self, graphs):
        n = len(graphs[0]['company_x'])
        active = torch.where(torch.stack([g['company_x'][:, -1] > 0 for g in graphs]).any(0))[0]
        if self.core_kind == 'quantum':
            state = self.memory.initial_real(len(active))
        else:
            state = graphs[0]['company_x'].new_zeros((len(active), self.out_dim))
        for g in graphs:
            message = self.messages(g, active, n)
            if self.core_kind == 'quantum':
                angles = torch.pi * torch.tanh(self.to_angles(message))
                gates = self.memory.gates(angles.reshape(-1, self.layers, 2, self.n_qubits))
                state = self.memory.step_real(*state, gates)
            else:
                state = self.recurrent(torch.tanh(self.to_angles(message)), state)
        features = self.memory.readout_real(*state) if self.core_kind == 'quantum' else state
        if self.core_kind == 'quantum' and getattr(self, 'shots', None):
            # Finite-shot estimate of each +-1-valued Pauli expectation: variance (1 - <P>^2) / shots.
            generator = torch.Generator().manual_seed(self.noise_seed)
            noise = torch.randn(features.shape, generator=generator)
            features = (features + noise * ((1 - features.square()).clamp_min(0) / self.shots).sqrt()).clamp(-1, 1)
        result = features.new_zeros((n, self.out_dim))
        result[active] = features
        return result


class HybridPairNet(nn.Module):
    """Same pair decoder as the classical Temporal Graph Neural Network, wider input only by readout size."""

    def __init__(self, core='quantum', hidden=24, n_qubits=6, layers=2):
        super().__init__()
        self.encoder = HybridCaseEncoder(core, 16, n_qubits, layers)
        width = self.encoder.out_dim
        self.pair = nn.Sequential(nn.Linear(44 + 2 * width, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, a, b, embeddings=None):
        left, right = embeddings[a], embeddings[b]
        return self.pair(torch.cat((x, left * right, (left - right).abs()), dim=1)).squeeze(1)


def factory(core, n_qubits=6, layers=2):
    return lambda graph, hidden: HybridPairNet(core, hidden, n_qubits, layers)


def parameter_counts(model):
    encoder = sum(p.numel() for p in model.encoder.parameters())
    quantum = sum(p.numel() for p in model.encoder.memory.parameters()) if model.encoder.core_kind == 'quantum' else 0
    return dict(total=sum(p.numel() for p in model.parameters()), encoder=encoder, quantum_circuit=quantum)
