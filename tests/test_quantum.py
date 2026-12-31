import unittest

import torch

from src.quantum import (
    QuantumCircuitLayer,
    QuantumConv2d,
    QuantumConvCNN,
    QuantumHeadCNN,
)


class QuantumCircuitLayerTests(unittest.TestCase):
    def test_zero_angles_and_weights_measure_zero_state(self):
        circuit = QuantumCircuitLayer(num_qubits=4, num_layers=1)
        with torch.no_grad():
            circuit.weights.zero_()

        measurements = circuit(torch.zeros(3, 4))

        torch.testing.assert_close(measurements, torch.ones(3, 4))

    def test_rejects_wrong_angle_shape(self):
        circuit = QuantumCircuitLayer(num_qubits=4)

        with self.assertRaisesRegex(ValueError, "angles must have shape"):
            circuit(torch.zeros(2, 3))

    def test_circuit_is_differentiable(self):
        circuit = QuantumCircuitLayer(num_qubits=4, num_layers=1)
        angles = torch.randn(2, 4, requires_grad=True)

        circuit(angles).sum().backward()

        self.assertIsNotNone(angles.grad)
        self.assertIsNotNone(circuit.weights.grad)
        self.assertTrue(torch.isfinite(angles.grad).all())
        self.assertTrue(torch.isfinite(circuit.weights.grad).all())


class QuantumModelTests(unittest.TestCase):
    def test_quantum_convolution_preserves_expected_patch_grid(self):
        layer = QuantumConv2d(num_layers=1)
        images = torch.randn(2, 1, 28, 28)

        outputs = layer(images)

        self.assertEqual(tuple(outputs.shape), (2, 4, 14, 14))
        outputs.mean().backward()
        self.assertIsNotNone(layer.circuit.weights.grad)

    def test_hybrid_models_return_class_logits_and_backpropagate(self):
        images = torch.randn(2, 1, 28, 28)
        quantum_conv = QuantumConvCNN(num_classes=10, num_layers=1)
        feature_maps = quantum_conv.features(quantum_conv.quantum_conv(images))
        self.assertEqual(tuple(feature_maps.shape), (2, 64, 7, 7))

        models = (
            QuantumHeadCNN(num_classes=10, num_layers=1),
            quantum_conv,
        )
        for model in models:
            with self.subTest(model=type(model).__name__):
                logits = model(images)
                self.assertEqual(tuple(logits.shape), (2, 10))
                logits.sum().backward()
                circuit = (
                    model.quantum_layer
                    if isinstance(model, QuantumHeadCNN)
                    else model.quantum_conv.circuit
                )
                self.assertIsNotNone(circuit.weights.grad)


if __name__ == "__main__":
    unittest.main()
