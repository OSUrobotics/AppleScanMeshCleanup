import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import split_texture


class SplitTextureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_texture_name_comes_before_first_underscore(self):
        self.assertEqual(
            split_texture._texture_apple_name(Path("PinkLady_012_fullres.jpg")),
            "PinkLady",
        )
        with self.assertRaises(ValueError):
            split_texture._texture_apple_name(Path("texture.jpg"))

    def test_split_layers_preserves_dimensions_and_neutral_detail(self):
        source = self.root / "Gala_001.jpg"
        Image.new("RGB", (32, 24), (180, 90, 40)).save(source)
        base_path, detail_path, size = split_texture._split_texture_layers(
            source, self.root
        )
        self.assertEqual(size, (32, 24))
        with Image.open(base_path) as base, Image.open(detail_path) as detail:
            self.assertEqual(base.size, size)
            self.assertEqual(detail.size, size)
            self.assertEqual(detail.getpixel((16, 12)), (128, 128, 128))

    def test_kmeans_ignores_black_pixels_and_returns_requested_palette_size(self):
        source = self.root / "Gala_001.png"
        image = Image.new("RGB", (30, 20), "black")
        for x in range(10, 20):
            for y in range(20):
                image.putpixel((x, y), (255, 0, 0))
        for x in range(20, 30):
            for y in range(20):
                image.putpixel((x, y), (0, 255, 0))
        image.save(source)

        colors = split_texture.find_dominant_colors(source, n_color_clusters=2)
        quantized = {tuple(round(channel * 255) for channel in color) for color in colors}
        self.assertEqual(quantized, {(255, 0, 0), (0, 255, 0)})

        with self.assertRaises(ValueError):
            split_texture.find_dominant_colors(source, n_color_clusters=3)

    def test_analysis_cache_and_prepared_layers_can_be_reused(self):
        source_dir = self.root / "textures"
        source_dir.mkdir()
        source = source_dir / "Gala_001.png"
        image = Image.new("RGB", (20, 20), "black")
        for x in range(10, 20):
            for y in range(20):
                image.putpixel((x, y), (255, 120, 10))
        image.save(source)

        cache = split_texture.analyze_texture_directory(
            source_dir, n_color_clusters=1, output_path=self.root / "colors.json"
        )
        palettes = split_texture.load_dominant_color_data(
            cache, source_dir, n_color_clusters=1
        )
        self.assertEqual(len(palettes[source.resolve()]), 1)
        Image.new("RGB", (4, 4), "red").save(source_dir / "Gala_002.png")
        with self.assertRaises(ValueError):
            split_texture.load_dominant_color_data(
                cache, source_dir, n_color_clusters=1
            )
        (source_dir / "Gala_002.png").unlink()

        metadata = split_texture.prepare_texture_variation_data(
            source, self.root / "prepared" / source.name, palettes[source.resolve()], seed=9
        )
        first = split_texture.load_texture_variation_data(metadata, source_texture=source)
        second = split_texture.load_texture_variation_data(metadata, source_texture=source)
        self.assertEqual(first["noise"], second["noise"])
        self.assertTrue(first["base_image_path"].is_file())
        self.assertTrue(first["detail_image_path"].is_file())
        source.unlink()
        mesh = self.root / "apple_fullres.obj"
        mesh.write_text("o apple\n", encoding="utf-8")
        output = self.root / "variation.png"
        with patch.object(split_texture, "_launch_bake", return_value=output) as launch:
            split_texture.create_texture_variation(mesh, metadata, output, seed=10)
        worker_arguments = launch.call_args.args[0]
        self.assertEqual(worker_arguments[0], "variation")
        self.assertEqual(worker_arguments[7], "10")
        self.assertTrue(Path(worker_arguments[3]).is_file())
        self.assertTrue(Path(worker_arguments[4]).is_file())

    def test_dominant_color_grid_has_one_row_per_texture(self):
        palettes = {
            Path("Envy_001.png"): [(0.8, 0.1, 0.1), (0.2, 0.05, 0.04)],
            Path("Gala_001.png"): [(0.8, 0.4, 0.1), (0.3, 0.1, 0.05)],
        }
        output = split_texture.create_dominant_color_grid(
            palettes, self.root / "dominant_colors.png"
        )
        with Image.open(output) as image:
            self.assertEqual(image.size, (508, 208))

    def test_reconstruction_saves_gradient_settings_and_launches_bake(self):
        source = self.root / "Gala_001.png"
        Image.new("RGB", (18, 12), "orange").save(source)
        mesh = self.root / "apple.obj"
        mesh.write_text("o apple\n", encoding="utf-8")
        output_dir = self.root / "reconstructed"
        output = output_dir / "Gala_001_base_layer_reconstructed.jpg"

        with patch.object(split_texture, "_launch_bake", return_value=output) as launch:
            result = split_texture.reconstruct_base_layer(
                mesh,
                source,
                output_dir,
                [(0.8, 0.2, 0.1), (0.9, 0.5, 0.2)],
            )

        self.assertEqual(result, output)
        parameter_path = output_dir / "Gala_001_base_layer_reconstructed.json"
        parameters = json.loads(parameter_path.read_text(encoding="utf-8"))
        self.assertEqual(parameters["vertical_gradient"]["type"], "EASING")
        self.assertEqual(parameters["radial_gradient"]["type"], "RADIAL")
        self.assertEqual(parameters["highlight_gradient"]["type"], "QUADRATIC_SPHERE")
        self.assertEqual(launch.call_args.args[0][0], "reconstruct")
        self.assertEqual(launch.call_args.args[0][3:5], ["18", "12"])

    def test_comparison_image_contains_every_map(self):
        textures = []
        for index, color in enumerate(((200, 30, 20), (20, 40, 200), (30, 180, 40))):
            path = self.root / f"map_{index}.png"
            Image.new("RGB", (16, 12), color).save(path)
            textures.append(path)
        mesh = self.root / "apple.obj"
        mesh.write_text("o apple\n", encoding="utf-8")

        def fake_render(_mesh, paths, output_dir, _blender):
            self.assertTrue(_mesh.is_file())
            self.assertIsNone(_blender)
            output_dir.mkdir(parents=True, exist_ok=True)
            previews = []
            for index, path in enumerate(paths):
                preview = output_dir / f"preview_{index:04d}.png"
                with Image.open(path) as image:
                    image.save(preview)
                previews.append(preview)
            return previews

        with patch.object(split_texture, "_render_texture_previews", side_effect=fake_render):
            output = split_texture.create_comparison_image(
                textures, self.root / "comparison.png", columns=2, mesh_path=mesh
            )
        with Image.open(output) as image:
            self.assertEqual(image.size, (640, 720))

    def test_directory_workflow_creates_base_and_variations_for_each_map(self):
        source = self.root / "textures"
        source.mkdir()
        Image.new("RGB", (8, 8), "red").save(source / "Envy_002.jpg")
        Image.new("RGB", (8, 8), "green").save(source / "Gala_001.png")
        (source / "notes.txt").write_text("not a texture", encoding="utf-8")
        mesh = self.root / "apple_fullres.obj"
        mesh.write_text("o apple\n", encoding="utf-8")
        output = self.root / "variations"
        apple_names = []
        seeds = []

        def fake_base(mesh, destination, apple_name, **kwargs):
            self.assertTrue(mesh.is_file())
            self.assertEqual(kwargs["size"], split_texture.DEFAULT_BASE_SIZE)
            self.assertEqual(len(kwargs["dominant_colors"]), 1)
            apple_names.append(apple_name)
            Image.new("RGB", (8, 8), "gray").save(destination)
            return destination

        def fake_variation(mesh, texture, destination, **kwargs):
            self.assertTrue(mesh.is_file())
            self.assertTrue(texture.is_file())
            seeds.append(kwargs["seed"])
            Image.new("RGB", (8, 8), "blue").save(destination)
            return destination

        def fake_reconstruction(mesh, texture, destination, dominant_colors, **kwargs):
            self.assertTrue(mesh.is_file())
            self.assertTrue(texture.is_file())
            self.assertEqual(len(dominant_colors), 1)
            output = destination / f"{texture.stem}_base_layer_reconstructed.jpg"
            Image.new("RGB", (8, 8), "orange").save(output)
            return output

        def fake_comparison(paths, destination, **kwargs):
            self.assertEqual(len(paths), 6)
            self.assertEqual(kwargs["mesh_path"], mesh.resolve())
            Image.new("RGB", (16, 16), "white").save(destination)
            return destination

        with (
            patch.object(
                split_texture,
                "reconstruct_base_layer",
                side_effect=fake_reconstruction,
            ),
            patch.object(split_texture, "create_base_texture", side_effect=fake_base),
            patch.object(split_texture, "create_texture_variation", side_effect=fake_variation),
            patch.object(
                split_texture,
                "create_comparison_image",
                side_effect=fake_comparison,
            ),
        ):
            outputs = split_texture.process_texture_directory(
                source,
                n_color_clusters=1,
                mesh_path=mesh,
                output_dir=output,
                variation_count=1,
            )

        self.assertEqual(apple_names, ["Envy", "Gala"])
        self.assertEqual(seeds, [0, 1])
        self.assertEqual(len(outputs), 6)
        self.assertTrue((output / "comparison.png").is_file())
        self.assertTrue((output / "dominant_colors.png").is_file())
        self.assertEqual(
            {path.name for path in outputs},
            {
                "Envy_002_base_layer_reconstructed.jpg",
                "Envy_002_base.jpg",
                "Envy_002_variation_001.jpg",
                "Gala_001_base_layer_reconstructed.jpg",
                "Gala_001_base.jpg",
                "Gala_001_variation_001.jpg",
            },
        )


if __name__ == "__main__":
    unittest.main()
