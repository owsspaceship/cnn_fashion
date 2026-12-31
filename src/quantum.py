"""Small, differentiable state-vector layers for quantum-CNN experiments."""

import math

import torch
import torch.nn.functional as functional
from torch import nn

from .model import FashionCNN


def _ry_matrix(angles):
    cosine = torch.cos(angles / 2)
    sine = torch.sin(angles / 2)
    return torch.stack(
        (
            torch.stack((cosine, -sine), dim=-1),
            torch.stack((sine, cosine), dim=-1),
        ),
        dim=-2,
    ).to(torch.complex64)


def _rz_matrix(angles):
    phase = torch.polar(torch.ones_like(angles), angles / 2)
    return torch.diag_embed(torch.stack((phase.conj(), phase), dim=-1))


def _apply_single_qubit_gate(state, gate, wire, num_qubits):
    batch_size = state.shape[0]
    shaped = state.reshape(batch_size, *([2] * num_qubits))
    moved = shaped.movedim(wire + 1, -1).contiguous().reshape(batch_size, -1, 2)
    if gate.ndim == 2:
        updated = torch.matmul(moved, gate.transpose(0, 1))
    else:
        updated = torch.bmm(moved, gate.transpose(1, 2))
    shaped_updated = updated.reshape(batch_size, *([2] * num_qubits))
    return (
        shaped_updated.movedim(-1, wire + 1)
        .contiguous()
        .reshape(batch_size, -1)
    )


class QuantumCircuitLayer(nn.Module):
    """Batched angle-encoding variational circuit with Z-expectation outputs."""

    def __init__(self, num_qubits=4, num_layers=2):
        super().__init__()
        if num_qubits < 2:
            raise ValueError("num_qubits must be at least 2")
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.weights = nn.Parameter(torch.empty(num_layers, num_qubits, 2))
        nn.init.uniform_(self.weights, -0.1, 0.1)
        basis = torch.arange(2**num_qubits)
        wires = torch.arange(num_qubits)[:, None]
        z_observables = 1 - 2 * ((basis[None, :] >> wires) & 1)
        self.register_buffer("z_observables", z_observables.to(torch.float32))
        self.register_buffer("basis", basis)

    def forward(self, angles):
        if angles.ndim != 2 or angles.shape[1] != self.num_qubits:
            raise ValueError(
                f"angles must have shape (batch, {self.num_qubits})"
            )
        if not torch.is_floating_point(angles):
            raise TypeError("angles must be floating-point values")

        batch_size = angles.shape[0]
        state = torch.zeros(
            batch_size,
            2**self.num_qubits,
            dtype=torch.complex64,
            device=angles.device,
        )
        state[:, 0] = 1
        for wire in range(self.num_qubits):
            state = _apply_single_qubit_gate(
                state,
                _ry_matrix(angles[:, wire]),
                wire,
                self.num_qubits,
            )

        for layer in range(self.num_layers):
            for wire in range(self.num_qubits):
                state = _apply_single_qubit_gate(
                    state,
                    _ry_matrix(self.weights[layer, wire, 0]),
                    wire,
                    self.num_qubits,
                )
                state = _apply_single_qubit_gate(
                    state,
                    _rz_matrix(self.weights[layer, wire, 1]),
                    wire,
                    self.num_qubits,
                )
            for control in range(self.num_qubits):
                target = (control + 1) % self.num_qubits
                permutation = torch.where(
                    ((self.basis >> control) & 1).bool(),
                    self.basis ^ (1 << target),
                    self.basis,
                )
                state = state.index_select(1, permutation)

        probabilities = state.abs().square()
        return probabilities @ self.z_observables.transpose(0, 1)


class QuantumConv2d(nn.Module):
    """A shared four-qubit circuit applied to non-overlapping image patches."""

    def __init__(self, num_layers=2):
        super().__init__()
        self.num_qubits = 4
        self.stride = 2
        self.circuit = QuantumCircuitLayer(self.num_qubits, num_layers)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("images must have shape (batch, 1, height, width)")
        height, width = images.shape[-2:]
        if height < 2 or width < 2:
            raise ValueError("image height and width must be at least 2")

        patches = functional.unfold(
            images, kernel_size=2, stride=self.stride
        )
        patch_angles = torch.tanh(patches.transpose(1, 2)) * math.pi
        expectations = self.circuit(patch_angles.reshape(-1, self.num_qubits))
        output_height = (height - 2) // self.stride + 1
        output_width = (width - 2) // self.stride + 1
        return (
            expectations.reshape(images.shape[0], -1, self.num_qubits)
            .transpose(1, 2)
            .reshape(images.shape[0], self.num_qubits, output_height, output_width)
        )


class QuantumHeadCNN(nn.Module):
    """Classical CNN feature extractor with a variational quantum classifier head."""

    def __init__(self, num_classes=10, num_qubits=4, num_layers=2):
        super().__init__()
        backbone = FashionCNN(num_classes=num_classes)
        self.features = backbone.features
        self.embedding = backbone.embedding
        self.angle_encoder = nn.Linear(128, num_qubits)
        self.quantum_layer = QuantumCircuitLayer(num_qubits, num_layers)
        self.dropout = nn.Dropout(0.25)
        self.output = nn.Linear(num_qubits, num_classes)

    def forward(self, images):
        feature_maps = self.features(images)
        embedding = self.embedding(
            torch.flatten(feature_maps, start_dim=1)
        )
        angles = torch.tanh(self.angle_encoder(embedding)) * math.pi
        measurements = self.quantum_layer(angles)
        return self.output(self.dropout(measurements))


class QuantumConvCNN(nn.Module):
    """CNN replacing its first convolution and pool with a quantum patch layer."""

    def __init__(self, num_classes=10, num_layers=2):
        super().__init__()
        self.quantum_conv = QuantumConv2d(num_layers=num_layers)
        self.features = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(4, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        with torch.no_grad():
            feature_size = self.features(torch.zeros(1, 4, 14, 14)).numel()
        self.embedding = nn.Sequential(nn.Linear(feature_size, 128), nn.ReLU())
        self.dropout = nn.Dropout(0.25)
        self.output = nn.Linear(128, num_classes)

    def forward(self, images):
        feature_maps = self.features(self.quantum_conv(images))
        embedding = self.embedding(
            torch.flatten(feature_maps, start_dim=1)
        )
        return self.output(self.dropout(embedding))
