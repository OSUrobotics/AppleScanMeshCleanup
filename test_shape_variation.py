import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import shape_variation


class ShapeVariationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.mesh_dir = self.root / "meshes"
        self.mesh_dir.mkdir()
        self.mesh_text = (
            "mtllib sample.mtl\n"
            "v 0 0 0\n"
            "v 1 0 0\n"
            "v 0 1 0\n"
            "vt 0 0\n"
            "vt 1 0\n"
            "vt 0 1\n"
            "f 1/1 2/2 3/3\n"
        )
        for number, shift in ((1, 0.0), (2, 0.2), (3, 0.4)):
            text = self.mesh_text.replace("v 1 0 0", f"v 1 {shift} 0")
            (self.mesh_dir / f"Envy_{number:03d}_FullRes.obj").write_text(text, encoding="utf-8")
        self.template = self.mesh_dir / "Envy_001_FullRes.obj"
        self.model_path = self.root / "model.npz"
        for number in (1, 2, 3):
            (self.mesh_dir / f"Envy_{number:03d}_FullRes.jpg").write_bytes(f"texture {number}".encode())

    def test_computes_and_saves_reconstructible_weights_for_all_meshes(self):
        pca = shape_variation.compute_shape_variation(self.mesh_dir, self.model_path)

        self.assertEqual(pca.components.shape, (1, 9))
        self.assertEqual(pca.apple_ids, [1, 2, 3])
        samples = np.stack(
            [shape_variation.read_obj(path)[0].reshape(-1) for path in sorted(self.mesh_dir.glob("*.obj"))]
        )
        np.testing.assert_allclose(pca.mean + pca.weights @ pca.components, samples, atol=1e-12)
        loaded = shape_variation._load_shape_pca(self.model_path)
        np.testing.assert_allclose(loaded.weights, pca.weights)
        np.testing.assert_array_equal(loaded.apple_ids, pca.apple_ids)

    def test_perturbs_saved_weights_and_reconstructs_original_at_zero_scale(self):
        pca = shape_variation.compute_shape_variation(self.mesh_dir, self.model_path)
        rng = np.random.default_rng(42)
        expected_rng = np.random.default_rng(42)
        noise = expected_rng.normal(size=len(pca.components)) * np.sqrt(pca.explained_variance) * 0.2
        expected = pca.mean + (pca.weights[2] + noise) @ pca.components
        np.testing.assert_allclose(shape_variation._keep_similar_to_original(pca, 2, rng=rng), expected)
        for index, path in enumerate(sorted(self.mesh_dir.glob("*.obj"))):
            np.testing.assert_allclose(
                shape_variation._keep_similar_to_original(pca, index, closeness_scale=0),
                shape_variation.read_obj(path)[0].reshape(-1),
                atol=1e-12,
            )

    def test_generates_repeatable_variations_from_saved_model(self):
        pca = shape_variation.compute_shape_variation(self.mesh_dir, self.model_path)
        texture_path = self.mesh_dir / "placeholder.jpg"
        with patch.object(shape_variation, "_process_mesh"), patch.object(
            shape_variation, "_keep_similar_to_original", wraps=shape_variation._keep_similar_to_original
        ) as keep_similar:
            first = shape_variation.generate_random_variations(
                self.template, texture_path, self.model_path, 8, self.root / "first", seed=42
            )
            chosen = [call.kwargs["which"] for call in keep_similar.call_args_list]
            self.assertEqual(len(chosen), 8)
            self.assertIn(0, chosen)
            self.assertIn(len(pca.weights) - 1, chosen)
            second = shape_variation.generate_random_variations(
                self.template, texture_path, self.model_path, 8, self.root / "second", seed=42
            )

        self.assertEqual([path.name for path in first], [f"Envy_var_{i:04d}.obj" for i in range(1, 9)])
        self.assertEqual([path.read_text() for path in first], [path.read_text() for path in second])
        self.assertEqual(
            [path.with_suffix(".jpg").read_bytes() for path in first],
            [path.with_suffix(".jpg").read_bytes() for path in second],
        )
        self.assertFalse(np.array_equal(shape_variation.read_obj(first[0])[0], shape_variation.read_obj(first[1])[0]))

    def test_identical_meshes_and_zero_variations(self):
        for path in self.mesh_dir.glob("*.obj"):
            path.write_text(self.mesh_text, encoding="utf-8")
        pca = shape_variation.compute_shape_variation(self.mesh_dir, self.model_path)
        self.assertEqual(pca.weights.shape, (3, 0))
        np.testing.assert_allclose(shape_variation._keep_similar_to_original(pca, 1), pca.mean)
        self.assertEqual(
            shape_variation.generate_random_variations(
                self.template, self.mesh_dir / "placeholder.jpg", pca, 0, self.root / "empty", seed=1
            ),
            [],
        )

    def test_rejects_meshes_with_different_topology(self):
        (self.mesh_dir / "Envy_003_FullRes.obj").write_text(
            self.mesh_text.replace("f 1/1 2/2 3/3", "f 1/1 3/3 2/2"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "same vertex count and face topology"):
            shape_variation.compute_shape_variation(self.mesh_dir, self.model_path)

    def test_rejects_invalid_variation_count(self):
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            shape_variation.generate_random_variations(
                self.template, self.mesh_dir / "placeholder.jpg", self.model_path, -1, self.root / "output"
            )

    def test_generate_command_accepts_default_parameters(self):
        with patch("sys.argv", ["shape_variation.py", "generate"]), patch.object(
            shape_variation, "generate_random_variations", return_value=[]
        ) as generate, patch("builtins.print"):
            shape_variation.main()
        self.assertEqual(generate.call_args.kwargs["num_variations"], 15)


if __name__ == "__main__":
    unittest.main()
