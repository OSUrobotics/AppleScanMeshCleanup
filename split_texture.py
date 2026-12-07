"""

For each of the texture map images in the given directory, render them on the apple_fullres.obj mesh (just set the texture map to be the one from the directory.) Create a 3D texture for each textured sphere using Blender's texture system. The 3D texture should have two parts, a slowly varying base color and a high-frequency detail layer.

Information:
The apple_fullres.obj mesh is a sphere
The 3D base color layer should capture the overall color variations of the apple, while the high-frequency detail layer should capture fine texture details.
It should be possible to make more similar textures by adding noise to both the base color layer and the high frequency layer.

Create one function that produces a mesh texture with only the base colors.
Create another function that creates a variation of a specific texture by adding noise to both the base color layer and the high-frequency detail layer, then bakes the resulting texture on to the apple_fullres.obj mesh and outputs the resulting texture map in a variations folder.

The expected average color for the texture can be found in average_colors, with the name of the apple variety as the argument.
The texture files start with the name of the apple variety (separated by an underscore).

Create a function that makes an image of all of the rendered examples, combining them into a single image for easy comparison.

There is already a method to bake textures in bake_textures.py called _bake_in_blender; it can be used to bake the resulting textures onto the apple_fullres.obj mesh.

Read in all of the texture maps and run k-means clustering on the non-black pixels to identify the dominant colors.
n_color_clusters should be specified to determine the number of dominant colors in the texture maps.
Use these dominant colors to guide the creation of the base color layer in the 3D texture, in addition to the color provided
by the average color for the apple variety as returned by average_colors.

Create an image that shows all of the identified dominant colors across all of the texture maps
Create a function that generates this image, arranging the dominant colors in a grid for easy visualization.
Bake procedural apple texture maps and create a comparison contact sheet.

3d base color texture is made by combining a collection of GradientTextures plus ColorRamps
using a Linear/Quadratic/Easing ramp from top to bottom, one or more spherical/quadratic sphere ramps
to handle yellow and blush regions on the apple surface.

For each texture map, find a collection of dominat color maps and gradient textures so that the base color
of the rendered object is roughly the same as the original texture.

To create variations of the base color, add noise to the placement of the ramps and the colors used to make
the color ramps

Run ``python split_texture.py TEXTURE_DIR`` to bake one base-color map and
procedural variations of each texture image into ``TEXTURE_DIR/variations``.
Blender must be installed; use ``--blender`` to specify its executable.
Pass ``--n-color-clusters`` to choose the number of dominant colors extracted
from each input texture; the palette grid is saved as ``dominant_colors.png``.
Use ``--analyze-only`` to save palettes for later runs, or
``--prepare-data-only`` to save reusable base/detail/noise data per texture.
``analyze_texture_directory`` stores palette JSON, while
``prepare_texture_variation_data`` stores each image's layers and noise settings
for repeated calls to ``create_texture_variation``.
The directory workflow also saves Gradient Texture/ColorRamp settings as
``*_base_layer_reconstructed.json`` and bakes the reconstructed map as
``*_base_layer_reconstructed.jpg`` for each source texture.

"""

import argparse
import colorsys
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence


SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_MESH_PATH = SCRIPT_PATH.parent / "DataCanonical" / "apple_fullres.obj"
TEXTURE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
DEFAULT_BASE_SIZE = 2048
DEFAULT_BASE_NOISE = 0.08
DEFAULT_DETAIL_NOISE = 0.035
CONTACT_CELL_SIZE = (320, 360)
ColorRGB = tuple[float, float, float]
DATA_FORMAT_VERSION = 1


def average_colors(apple_name: str) -> tuple[tuple[float, float, float], ...]:
    if "Envy" in apple_name:
        Ka = (0.15, 0.03, 0.03)
        Kd = (0.65, 0.12, 0.10)
        Ks = (0.18, 0.18, 0.18)
    elif "Gala" in apple_name:
        Ka = (0.18, 0.06, 0.03)
        Kd = (0.78, 0.28, 0.12)
        Ks = (0.15, 0.15, 0.15)
    elif "PinkLady" in apple_name:
        Ka = (0.19, 0.07, 0.07)
        Kd = (0.82, 0.30, 0.32)
        Ks = (0.15, 0.18, 0.15)
    elif "CosmicCrisp" in apple_name:
        Ka = (0.10, 0.02, 0.02)
        Kd = (0.42, 0.07, 0.09)
        Ks = (0.15, 0.15, 0.15)
    elif "HoneyCrisp" in apple_name:
        Ka = (0.17, 0.05, 0.03)
        Kd = (0.74, 0.22, 0.14)
        Ks = (0.15, 0.15, 0.15)
    else:
        Ka = (0.15, 0.03, 0.03)
        Kd = (0.65, 0.12, 0.10)
        Ks = (0.18, 0.18, 0.18)
    return Ka, Kd, Ks


def _texture_apple_name(texture_path: Path) -> str:
    prefix, separator, _ = texture_path.stem.partition("_")
    if not separator or not prefix:
        raise ValueError(f"Texture filename must begin with an apple variety and underscore: {texture_path.name}")
    return prefix


def _validated_texture_path(path: str | Path, description: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{description} not found: {resolved}")
    if resolved.suffix.lower() not in TEXTURE_EXTENSIONS:
        raise ValueError(f"{description} must be a supported image: {resolved}")
    return resolved


def _validate_cluster_count(n_color_clusters: int) -> None:
    if isinstance(n_color_clusters, bool) or not isinstance(n_color_clusters, int) or n_color_clusters <= 0:
        raise ValueError("The number of color clusters must be a positive integer.")


def _kmeans(samples: Any, n_clusters: int) -> tuple[Any, Any]:
    import numpy as np

    unique_colors = np.unique(samples, axis=0)
    if len(unique_colors) < n_clusters:
        raise ValueError(
            f"Cannot find {n_clusters} distinct colors in {len(unique_colors)} non-black colors."
        )

    rng = np.random.default_rng(0)
    centers = np.empty((n_clusters, 3), dtype=np.float64)
    centers[0] = samples[int(rng.integers(len(samples)))]
    closest_distances = np.sum((samples - centers[0]) ** 2, axis=1)
    for index in range(1, n_clusters):
        distance_sum = float(closest_distances.sum())
        if distance_sum <= 0:
            remaining = unique_colors[
                ~np.any(np.all(unique_colors[:, None] == centers[None, :index], axis=2), axis=1)
            ]
            centers[index] = remaining[0]
        else:
            selected = int(rng.choice(len(samples), p=closest_distances / distance_sum))
            centers[index] = samples[selected]
        distances = np.sum((samples - centers[index]) ** 2, axis=1)
        closest_distances = np.minimum(closest_distances, distances)

    for _ in range(100):
        distances = np.sum((samples[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(distances, axis=1)
        counts = np.bincount(labels, minlength=n_clusters)
        updated = np.empty_like(centers)
        minimum_distances = np.min(distances, axis=1)
        for index in range(n_clusters):
            if counts[index]:
                updated[index] = samples[labels == index].mean(axis=0)
            else:
                sample_index = int(np.argmax(minimum_distances))
                updated[index] = samples[sample_index]
                minimum_distances[sample_index] = -1
        if np.allclose(updated, centers, atol=0.1):
            centers = updated
            break
        centers = updated

    distances = np.sum((samples[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(distances, axis=1)
    counts = np.bincount(labels, minlength=n_clusters)
    order = np.argsort(-counts, kind="stable")
    return centers[order], counts[order]


def find_dominant_colors(
    texture_path: str | Path,
    n_color_clusters: int,
    max_samples: int = 50_000,
) -> list[ColorRGB]:
    """Cluster the non-black pixels of one texture into dominant RGB colors."""
    import numpy as np
    from PIL import Image

    _validate_cluster_count(n_color_clusters)
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples <= 0:
        raise ValueError("The maximum sample count must be a positive integer.")
    texture = _validated_texture_path(texture_path, "Texture")
    with Image.open(texture) as source:
        rgba = source.convert("RGBA")
        rgba.thumbnail((1024, 1024), Image.Resampling.NEAREST)
        pixels = np.asarray(rgba, dtype=np.uint8)

    rgb_pixels = pixels[:, :, :3].reshape(-1, 3)
    alpha_pixels = pixels[:, :, 3].reshape(-1)
    non_black = (alpha_pixels > 0) & np.any(rgb_pixels != 0, axis=1)
    samples = rgb_pixels[non_black].astype(np.float64)
    if len(samples) == 0:
        raise ValueError(f"Texture contains no non-black pixels: {texture}")
    if len(samples) > max_samples:
        all_samples = samples
        indices = np.random.default_rng(0).choice(len(all_samples), max_samples, replace=False)
        samples = all_samples[indices]
        if len(np.unique(samples, axis=0)) < n_color_clusters:
            samples = all_samples

    centers, _ = _kmeans(samples, n_color_clusters)
    return [tuple(float(channel / 255.0) for channel in color) for color in centers]


def create_dominant_color_grid(
    dominant_colors: dict[Path, Sequence[ColorRGB]],
    output_path: str | Path,
    swatch_size: tuple[int, int] = (144, 88),
) -> Path:
    """Save a labeled grid showing each input texture's dominant colors."""
    from PIL import Image, ImageDraw, ImageFont

    if not dominant_colors:
        raise ValueError("At least one texture palette is required.")
    if (
        len(swatch_size) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in swatch_size)
    ):
        raise ValueError("Swatch dimensions must be positive integers.")
    cluster_counts = {len(colors) for colors in dominant_colors.values()}
    if 0 in cluster_counts or len(cluster_counts) != 1:
        raise ValueError("Each texture palette must contain the same positive number of colors.")

    swatch_width, swatch_height = swatch_size
    label_width = 220
    padding = 8
    columns = next(iter(cluster_counts))
    row_height = swatch_height + padding * 2
    image = Image.new(
        "RGB",
        (label_width + columns * swatch_width, len(dominant_colors) * row_height),
        "white",
    )
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for row, (texture_path, colors) in enumerate(dominant_colors.items()):
        y = row * row_height
        label = Path(texture_path).name
        draw.text((padding, y + row_height // 2 - 5), label, fill="black", font=font)
        for column, color in enumerate(colors):
            if len(color) != 3 or any(not math.isfinite(channel) or not 0 <= channel <= 1 for channel in color):
                raise ValueError(f"Invalid RGB color for {texture_path}: {color}")
            x = label_width + column * swatch_width
            rgb = tuple(round(channel * 255) for channel in color)
            draw.rectangle(
                (x + 2, y + padding, x + swatch_width - 3, y + row_height - padding - 1),
                fill=rgb,
                outline="black",
            )
            hex_color = "#{:02X}{:02X}{:02X}".format(*rgb)
            luminance = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
            text_color = "black" if luminance > 0.5 else "white"
            draw.text((x + padding, y + row_height - padding - 15), hex_color, fill=text_color, font=font)

    output = Path(output_path).expanduser().resolve()
    if output in {Path(path).expanduser().resolve() for path in dominant_colors}:
        raise ValueError("The dominant-color grid must not overwrite an input texture.")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    return output


def _build_reconstruction_parameters(
    apple_name: str,
    dominant_colors: Sequence[ColorRGB],
) -> dict[str, Any]:
    if not dominant_colors:
        raise ValueError("At least one dominant color is required for reconstruction.")
    for color in dominant_colors:
        if len(color) != 3 or any(not math.isfinite(channel) or not 0 <= channel <= 1 for channel in color):
            raise ValueError(f"Invalid dominant RGB color: {color}")

    average_color = average_colors(apple_name)[1]
    luminance = lambda color: 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
    sorted_colors = sorted(dominant_colors, key=luminance)
    darkest, brightest = sorted_colors[0], sorted_colors[-1]
    radial_colors = sorted(
        [average_color, *dominant_colors],
        key=lambda color: colorsys.rgb_to_hsv(*color)[0],
    )
    blush_color = max(
        dominant_colors,
        key=lambda color: color[0] - 0.5 * (color[1] + color[2]),
    )
    return {
        "format_version": DATA_FORMAT_VERSION,
        "apple_name": apple_name,
        "average_color": average_color,
        "dominant_colors": dominant_colors,
        "vertical_gradient": {
            "type": "EASING",
            "coordinate": "Generated.Y",
            "ramp_interpolation": "EASE",
            "stops": [
                [0.0, [0.5 * (darkest[i] + average_color[i]) for i in range(3)]],
                [0.34, list(darkest)],
                [0.5, list(average_color)],
                [0.72, list(brightest)],
                [1.0, [0.5 * (brightest[i] + average_color[i]) for i in range(3)]],
            ],
        },
        "radial_gradient": {
            "type": "RADIAL",
            "coordinate": "Generated.XZ",
            "center": [0.5, 0.5],
            "ramp_interpolation": "EASE",
            "stops": [
                [index / (len(radial_colors) - 1), list(color)]
                for index, color in enumerate(radial_colors)
            ],
            "mix_factor": 0.1,
        },
        "highlight_gradient": {
            "type": "QUADRATIC_SPHERE",
            "center": [0.28, 0.67, 0.5],
            "scale": [5.0, 4.0, 3.0],
            "mask_interpolation": "EASE",
            "mask_stops": [[0.0, 0.0], [0.55, 0.0], [0.9, 1.0], [1.0, 1.0]],
            "color": list(blush_color),
            "mix_factor": 0.12,
        },
    }


def reconstruct_base_layer(
    mesh_path: str | Path,
    texture_path: str | Path,
    output_dir: str | Path,
    dominant_colors: Sequence[ColorRGB],
    blender: str | Path | None = None,
) -> Path:
    """Reconstruct a gradient-based base map and save its node settings."""
    from PIL import Image

    mesh = _validated_mesh_path(mesh_path)
    texture = _validated_texture_path(texture_path, "Texture")
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    apple_name = _texture_apple_name(texture)
    parameters = _build_reconstruction_parameters(apple_name, dominant_colors)

    output = destination / f"{texture.stem}_base_layer_reconstructed.jpg"
    if output == mesh or output == texture:
        raise ValueError("The reconstructed texture must not overwrite its input mesh or map.")
    parameter_path = destination / f"{texture.stem}_base_layer_reconstructed.json"
    temporary_path = parameter_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    temporary_path.replace(parameter_path)
    with Image.open(texture) as source:
        width, height = source.size
    return _launch_bake(
        [
            "reconstruct",
            str(mesh),
            str(output),
            str(width),
            str(height),
            str(parameter_path),
        ],
        blender,
        output,
    )


def _texture_files(texture_dir: str | Path) -> list[Path]:
    directory = Path(texture_dir).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f"Texture directory not found: {directory}")
    textures = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in TEXTURE_EXTENSIONS
    )
    if not textures:
        raise FileNotFoundError(f"No supported texture images found in {directory}.")
    return textures


def analyze_texture_directory(
    texture_dir: str | Path,
    n_color_clusters: int,
    output_path: str | Path | None = None,
) -> Path:
    """Cluster each texture once and save reusable dominant-color data as JSON."""
    _validate_cluster_count(n_color_clusters)
    textures = _texture_files(texture_dir)
    palettes = {
        texture.name: {
            "size_bytes": texture.stat().st_size,
            "modified_ns": texture.stat().st_mtime_ns,
            "colors": find_dominant_colors(texture, n_color_clusters),
        }
        for texture in textures
    }
    cache_path = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else Path(texture_dir).expanduser().resolve() / "dominant_colors.json"
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": DATA_FORMAT_VERSION,
        "n_color_clusters": n_color_clusters,
        "textures": palettes,
    }
    temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_path.replace(cache_path)
    return cache_path


def load_dominant_color_data(
    cache_path: str | Path,
    texture_dir: str | Path,
    n_color_clusters: int,
) -> dict[Path, list[ColorRGB]]:
    """Load cached palettes, checking cluster count and source file fingerprints."""
    _validate_cluster_count(n_color_clusters)
    cache = Path(cache_path).expanduser().resolve()
    if not cache.is_file():
        raise FileNotFoundError(f"Dominant-color data not found: {cache}")
    payload = json.loads(cache.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid dominant-color data: {cache}")
    if payload.get("format_version") != DATA_FORMAT_VERSION:
        raise ValueError(f"Unsupported dominant-color data format: {cache}")
    if payload.get("n_color_clusters") != n_color_clusters:
        raise ValueError(
            f"Dominant-color data uses {payload.get('n_color_clusters')} clusters, "
            f"not the requested {n_color_clusters}: {cache}"
        )

    textures = _texture_files(texture_dir)
    entries = payload.get("textures")
    if not isinstance(entries, dict) or set(entries) != {texture.name for texture in textures}:
        raise ValueError(f"Dominant-color data does not match the input texture set: {cache}")

    palettes: dict[Path, list[ColorRGB]] = {}
    for texture in textures:
        entry = entries[texture.name]
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid dominant-color entry for {texture}: {cache}")
        stat = texture.stat()
        if entry.get("size_bytes") != stat.st_size or entry.get("modified_ns") != stat.st_mtime_ns:
            raise ValueError(f"Texture changed since dominant-color analysis: {texture}")
        colors = entry.get("colors")
        if not isinstance(colors, list) or len(colors) != n_color_clusters:
            raise ValueError(f"Invalid dominant-color palette for {texture}: {cache}")
        try:
            palette = [tuple(float(channel) for channel in color) for color in colors]
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid RGB values in dominant-color data for {texture}: {cache}") from error
        if any(
            len(color) != 3
            or any(not math.isfinite(channel) or not 0 <= channel <= 1 for channel in color)
            for color in palette
        ):
            raise ValueError(f"Invalid RGB value in dominant-color data for {texture}: {cache}")
        palettes[texture] = palette
    return palettes


def _validated_mesh_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Mesh not found: {resolved}")
    if resolved.suffix.lower() != ".obj":
        raise ValueError(f"Expected an OBJ mesh: {resolved}")
    return resolved


def _validated_output_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Output texture must use a .jpg, .jpeg, or .png extension.")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _blender_executable(explicit: str | Path | None) -> str:
    if explicit:
        executable = shutil.which(str(explicit))
    else:
        executable = shutil.which("blender")
        if not executable and sys.platform == "darwin":
            app_executable = Path("/Applications/Blender.app/Contents/MacOS/Blender")
            if app_executable.is_file():
                executable = str(app_executable)
    if not executable:
        raise FileNotFoundError("Blender executable not found; supply it with --blender.")
    return executable


def _launch_bake(
    worker_arguments: Sequence[str],
    blender: str | Path | None,
    output_path: Path,
) -> Path:
    command = [
        _blender_executable(blender),
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        str(SCRIPT_PATH),
        "--",
        *worker_arguments,
    ]
    subprocess.run(command, check=True)
    if not output_path.is_file():
        raise RuntimeError(f"Blender did not produce the expected texture map: {output_path}")
    return output_path


def create_base_texture(
    mesh_path: str | Path,
    output_path: str | Path,
    apple_name: str,
    dominant_colors: Sequence[ColorRGB],
    blender: str | Path | None = None,
    size: int = DEFAULT_BASE_SIZE,
) -> Path:
    """Bake a slowly varying, 3D base-color texture for an apple variety."""
    mesh = _validated_mesh_path(mesh_path)
    output = _validated_output_path(output_path)
    if output == mesh:
        raise ValueError("The output texture must not overwrite the input mesh.")
    if not apple_name.strip():
        raise ValueError("Apple variety must not be empty.")
    if not dominant_colors:
        raise ValueError("At least one dominant color is required for the base texture.")
    for color in dominant_colors:
        if len(color) != 3 or any(not math.isfinite(channel) or not 0 <= channel <= 1 for channel in color):
            raise ValueError(f"Invalid dominant RGB color: {color}")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("Texture size must be a positive integer.")
    return _launch_bake(
        [
            "base",
            str(mesh),
            str(output),
            apple_name,
            str(size),
            str(size),
            json.dumps(dominant_colors),
        ],
        blender,
        output,
    )


def _split_texture_layers(texture_path: Path, directory: Path) -> tuple[Path, Path, tuple[int, int]]:
    from PIL import Image, ImageChops, ImageFilter

    with Image.open(texture_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    blur_radius = max(1, round(min(width, height) * 0.012))
    base = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    detail = ImageChops.subtract(image, base, scale=1.0, offset=128)
    base_path = directory / "base.png"
    detail_path = directory / "detail.png"
    base.save(base_path)
    detail.save(detail_path)
    return base_path, detail_path, (width, height)


def _validate_noise_strengths(base_noise: float, detail_noise: float) -> None:
    for label, amount in (("Base noise", base_noise), ("Detail noise", detail_noise)):
        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(amount)
            or amount < 0
        ):
            raise ValueError(f"{label} strength must be finite and non-negative.")


def prepare_texture_variation_data(
    texture_path: str | Path,
    output_dir: str | Path,
    dominant_colors: Sequence[ColorRGB],
    seed: int = 0,
    base_noise: float = DEFAULT_BASE_NOISE,
    detail_noise: float = DEFAULT_DETAIL_NOISE,
) -> Path:
    """Save reusable blurred-base, detail, palette, and noise data for one texture."""
    texture = _validated_texture_path(texture_path, "Texture")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Variation seed must be an integer.")
    if not dominant_colors:
        raise ValueError("At least one dominant color is required.")
    for color in dominant_colors:
        if len(color) != 3 or any(not math.isfinite(channel) or not 0 <= channel <= 1 for channel in color):
            raise ValueError(f"Invalid dominant RGB color: {color}")
    _validate_noise_strengths(base_noise, detail_noise)

    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    base_path, detail_path, (width, height) = _split_texture_layers(texture, directory)
    average_color = average_colors(_texture_apple_name(texture))[1]
    source_stat = texture.stat()
    payload = {
        "format_version": DATA_FORMAT_VERSION,
        "texture_name": texture.name,
        "source_size_bytes": source_stat.st_size,
        "source_modified_ns": source_stat.st_mtime_ns,
        "apple_name": _texture_apple_name(texture),
        "average_color": average_color,
        "dominant_colors": dominant_colors,
        "base_layer": base_path.name,
        "detail_layer": detail_path.name,
        "width": width,
        "height": height,
        "noise": {
            "seed": seed,
            "base_strength": base_noise,
            "detail_strength": detail_noise,
        },
    }
    metadata_path = directory / "variation_data.json"
    temporary_path = metadata_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary_path.replace(metadata_path)
    return metadata_path


def load_texture_variation_data(
    metadata_path: str | Path,
    source_texture: str | Path | None = None,
) -> dict[str, Any]:
    """Load prepared texture layers and metadata for generating more variants."""
    from PIL import Image

    metadata_file = Path(metadata_path).expanduser().resolve()
    if not metadata_file.is_file():
        raise FileNotFoundError(f"Prepared texture data not found: {metadata_file}")
    data = json.loads(metadata_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid prepared texture data: {metadata_file}")
    if data.get("format_version") != DATA_FORMAT_VERSION:
        raise ValueError(f"Unsupported prepared texture-data format: {metadata_file}")
    if source_texture is not None:
        source = _validated_texture_path(source_texture, "Texture")
        stat = source.stat()
        if (
            source.name != data.get("texture_name")
            or stat.st_size != data.get("source_size_bytes")
            or stat.st_mtime_ns != data.get("source_modified_ns")
        ):
            raise ValueError(f"Texture changed since its variation data was prepared: {source}")

    base_path = metadata_file.parent / data.get("base_layer", "")
    detail_path = metadata_file.parent / data.get("detail_layer", "")
    if not base_path.is_file() or not detail_path.is_file():
        raise FileNotFoundError(f"Prepared texture layers are missing beside {metadata_file}")
    for layer_path in (base_path, detail_path):
        with Image.open(layer_path) as layer:
            if layer.size != (data.get("width"), data.get("height")):
                raise ValueError(f"Prepared texture layer has an unexpected size: {layer_path}")

    colors = data.get("dominant_colors")
    if not isinstance(colors, list) or not colors:
        raise ValueError(f"Prepared texture data has no dominant colors: {metadata_file}")
    try:
        dominant_colors = [tuple(float(channel) for channel in color) for color in colors]
    except (TypeError, ValueError) as error:
        raise ValueError(f"Prepared texture data has an invalid color palette: {metadata_file}") from error
    if any(
        len(color) != 3
        or any(not math.isfinite(channel) or not 0 <= channel <= 1 for channel in color)
        for color in dominant_colors
    ):
        raise ValueError(f"Prepared texture data has an invalid color palette: {metadata_file}")
    average_color = data.get("average_color")
    if not isinstance(average_color, list) or len(average_color) != 3:
        raise ValueError(f"Prepared texture data has no average color: {metadata_file}")
    data["average_color"] = tuple(float(channel) for channel in average_color)
    if any(not math.isfinite(channel) or not 0 <= channel <= 1 for channel in data["average_color"]):
        raise ValueError(f"Prepared texture data has an invalid average color: {metadata_file}")
    noise = data.get("noise")
    if not isinstance(noise, dict):
        raise ValueError(f"Prepared texture data has no noise settings: {metadata_file}")
    _validate_noise_strengths(noise.get("base_strength"), noise.get("detail_strength"))
    if isinstance(noise.get("seed"), bool) or not isinstance(noise.get("seed"), int):
        raise ValueError(f"Prepared texture data has an invalid noise seed: {metadata_file}")
    data["base_image_path"] = base_path
    data["detail_image_path"] = detail_path
    data["dominant_colors"] = dominant_colors
    return data


def create_texture_variation(
    mesh_path: str | Path,
    texture_data_path: str | Path,
    output_path: str | Path,
    seed: int | None = None,
    blender: str | Path | None = None,
    base_noise: float | None = None,
    detail_noise: float | None = None,
) -> Path:
    """Bake one variation from saved per-texture layers and noise settings."""
    mesh = _validated_mesh_path(mesh_path)
    data_path = Path(texture_data_path).expanduser().resolve()
    data = load_texture_variation_data(data_path)
    output = _validated_output_path(output_path)
    if output in {mesh, data_path, data["base_image_path"], data["detail_image_path"]}:
        raise ValueError("The output texture must not overwrite the mesh or prepared texture data.")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("Variation seed must be an integer.")
    effective_seed = data["noise"]["seed"] if seed is None else seed
    effective_base_noise = data["noise"]["base_strength"] if base_noise is None else base_noise
    effective_detail_noise = data["noise"]["detail_strength"] if detail_noise is None else detail_noise
    _validate_noise_strengths(effective_base_noise, effective_detail_noise)

    return _launch_bake(
        [
            "variation",
            str(mesh),
            str(output),
            str(data["base_image_path"]),
            str(data["detail_image_path"]),
            str(data["width"]),
            str(data["height"]),
            str(effective_seed),
            str(effective_base_noise),
            str(effective_detail_noise),
            data["apple_name"],
            json.dumps(data["dominant_colors"]),
            json.dumps(data["average_color"]),
        ],
        blender,
        output,
    )


def create_comparison_image(
    texture_paths: Sequence[str | Path],
    output_path: str | Path,
    columns: int = 4,
    mesh_path: str | Path = DEFAULT_MESH_PATH,
    blender: str | Path | None = None,
) -> Path:
    """Render the baked maps on the mesh and combine them into a contact sheet."""
    paths = [Path(path).expanduser().resolve() for path in texture_paths]
    if not paths:
        raise ValueError("At least one texture image is required for a comparison.")
    if isinstance(columns, bool) or not isinstance(columns, int) or columns <= 0:
        raise ValueError("The number of comparison columns must be a positive integer.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Texture image not found: {path}")
    mesh = _validated_mesh_path(mesh_path)

    output = Path(output_path).expanduser().resolve()
    if output in {*paths, mesh}:
        raise ValueError("The comparison image must not overwrite an input texture or mesh.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="split-texture-previews-") as temporary:
        preview_dir = Path(temporary)
        previews = _render_texture_previews(mesh, paths, preview_dir, blender)
        _assemble_contact_sheet(previews, [path.name for path in paths], output, columns)
    return output


def _assemble_contact_sheet(
    preview_paths: Sequence[Path],
    labels: Sequence[str],
    output_path: Path,
    columns: int,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    if len(preview_paths) != len(labels):
        raise ValueError("Each comparison preview must have exactly one label.")
    cell_width, cell_height = CONTACT_CELL_SIZE
    rows = math.ceil(len(preview_paths) / columns)
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (preview_path, label) in enumerate(zip(preview_paths, labels)):
        with Image.open(preview_path) as source:
            thumbnail = source.convert("RGB")
            thumbnail.thumbnail((cell_width - 24, cell_height - 64), Image.Resampling.LANCZOS)
        x = (index % columns) * cell_width
        y = (index // columns) * cell_height
        image_x = x + (cell_width - thumbnail.width) // 2
        sheet.paste(thumbnail, (image_x, y + 8))
        draw.text((x + 8, y + cell_height - 42), label, fill="black", font=font)
    sheet.save(output_path)


def _render_texture_previews(
    mesh_path: Path,
    texture_paths: Sequence[Path],
    output_dir: Path,
    blender: str | Path | None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    worker_arguments = [
        "preview",
        str(mesh_path),
        str(output_dir),
        *(str(path) for path in texture_paths),
    ]
    _blender_executable_path = _blender_executable(blender)
    command = [
        _blender_executable_path,
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        str(SCRIPT_PATH),
        "--",
        *worker_arguments,
    ]
    subprocess.run(command, check=True)
    previews = [output_dir / f"preview_{index:04d}.png" for index in range(len(texture_paths))]
    missing = [path for path in previews if not path.is_file()]
    if missing:
        raise RuntimeError(f"Blender did not produce comparison previews: {missing}")
    return previews


def process_texture_directory(
    texture_dir: str | Path,
    n_color_clusters: int,
    mesh_path: str | Path = DEFAULT_MESH_PATH,
    output_dir: str | Path | None = None,
    variation_count: int = 3,
    seed: int = 0,
    blender: str | Path | None = None,
    base_size: int = DEFAULT_BASE_SIZE,
) -> list[Path]:
    """Bake base maps and variations for each texture in a directory."""
    source_dir = Path(texture_dir).expanduser().resolve()
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Texture directory not found: {source_dir}")
    _validate_cluster_count(n_color_clusters)
    if isinstance(variation_count, bool) or not isinstance(variation_count, int) or variation_count < 0:
        raise ValueError("Variation count must be a non-negative integer.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Variation seed must be an integer.")

    textures = _texture_files(source_dir)
    mesh = _validated_mesh_path(mesh_path)
    destination = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else source_dir / "variations"
    )
    destination.mkdir(parents=True, exist_ok=True)
    palette_cache = destination / "dominant_colors.json"
    if not palette_cache.is_file():
        analyze_texture_directory(source_dir, n_color_clusters, palette_cache)
    palettes = load_dominant_color_data(palette_cache, source_dir, n_color_clusters)
    create_dominant_color_grid(palettes, destination / "dominant_colors.png")

    baked_paths: list[Path] = []
    for texture_index, texture in enumerate(textures):
        apple_name = _texture_apple_name(texture)
        baked_paths.append(
            reconstruct_base_layer(
                mesh,
                texture,
                destination,
                palettes[texture],
                blender=blender,
            )
        )
        data_dir = destination / "texture_data" / texture.name
        metadata_path = data_dir / "variation_data.json"
        if metadata_path.is_file():
            data = load_texture_variation_data(metadata_path, source_texture=texture)
            if data["dominant_colors"] != palettes[texture]:
                metadata_path = prepare_texture_variation_data(
                    texture,
                    data_dir,
                    palettes[texture],
                    seed=seed + texture_index * max(variation_count, 1),
                )
                data = load_texture_variation_data(metadata_path, source_texture=texture)
        else:
            metadata_path = prepare_texture_variation_data(
                texture,
                data_dir,
                palettes[texture],
                seed=seed + texture_index * max(variation_count, 1),
            )
            data = load_texture_variation_data(metadata_path, source_texture=texture)
        base_path = destination / f"{texture.stem}_base.jpg"
        baked_paths.append(
            create_base_texture(
                mesh,
                base_path,
                apple_name,
                dominant_colors=data["dominant_colors"],
                blender=blender,
                size=base_size,
            )
        )
        for index in range(variation_count):
            output = destination / f"{texture.stem}_variation_{index + 1:03d}.jpg"
            baked_paths.append(
                create_texture_variation(
                    mesh,
                    metadata_path,
                    output,
                    seed=seed + texture_index * max(variation_count, 1) + index,
                    blender=blender,
                )
            )
    create_comparison_image(
        baked_paths,
        destination / "comparison.png",
        mesh_path=mesh,
        blender=blender,
    )
    return baked_paths


def _bake_procedural_texture_in_blender(
    mesh_path: Path,
    output_path: Path,
    width: int,
    height: int,
    apple_name: str | None = None,
    dominant_colors: Sequence[ColorRGB] | None = None,
    average_color: ColorRGB | None = None,
    base_image_path: Path | None = None,
    detail_image_path: Path | None = None,
    seed: int = 0,
    base_noise: float = DEFAULT_BASE_NOISE,
    detail_noise: float = DEFAULT_DETAIL_NOISE,
) -> None:
    import bpy

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.bake_type = "EMIT"
    scene.render.bake.use_clear = True
    for obj in list(scene.objects):
        if obj.type == "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)

    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(
        filepath=str(mesh_path),
        use_split_objects=False,
        use_split_groups=False,
    )
    imported = [
        obj for obj in bpy.data.objects
        if obj not in before and obj.type == "MESH" and obj.data.polygons
    ]
    if len(imported) != 1:
        raise ValueError(f"Expected one nonempty mesh in {mesh_path}; found {len(imported)}.")
    obj = imported[0]
    if not obj.data.uv_layers:
        raise ValueError(f"Mesh has no UV coordinates: {mesh_path}")

    material = bpy.data.materials.new(name="ProceduralAppleTexture")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    links = material.node_tree.links
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    coordinates = nodes.new("ShaderNodeTexCoord")
    generated = coordinates.outputs["Generated"]
    rng = random.Random(seed)

    def noise_vector(scale: float, detail: float, offset: tuple[float, float, float]) -> Any:
        offset_node = nodes.new("ShaderNodeVectorMath")
        offset_node.operation = "ADD"
        offset_node.inputs[1].default_value = offset
        links.new(generated, offset_node.inputs[0])

        noise = nodes.new("ShaderNodeTexNoise")
        noise.noise_dimensions = "3D"
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = detail
        noise.inputs["Roughness"].default_value = 0.55
        links.new(offset_node.outputs["Vector"], noise.inputs["Vector"])

        combine = nodes.new("ShaderNodeCombineXYZ")
        for component in ("X", "Y", "Z"):
            links.new(noise.outputs["Fac"], combine.inputs[component])
        center = nodes.new("ShaderNodeVectorMath")
        center.operation = "SUBTRACT"
        center.inputs[1].default_value = (0.5, 0.5, 0.5)
        links.new(combine.outputs["Vector"], center.inputs[0])
        return noise, center.outputs["Vector"]

    def palette_ramp(noise: Any, diffuse: ColorRGB, colors: Sequence[ColorRGB]) -> Any:
        palette = [diffuse, *colors]
        palette.sort(key=lambda color: 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2])
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.18
        ramp.color_ramp.elements[0].color = tuple(palette[0]) + (1.0,)
        ramp.color_ramp.elements[1].position = 0.82
        ramp.color_ramp.elements[1].color = tuple(palette[-1]) + (1.0,)
        for index, color in enumerate(palette[1:-1], start=1):
            position = 0.18 + 0.64 * index / (len(palette) - 1)
            ramp.color_ramp.elements.new(position).color = tuple(color) + (1.0,)
        ramp.color_ramp.interpolation = "EASE"
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        return ramp

    if base_image_path is None:
        if apple_name is None or not dominant_colors:
            raise ValueError("An apple variety and dominant colors are required for the base-color bake.")
        diffuse = average_color if average_color is not None else average_colors(apple_name)[1]
        noise, _ = noise_vector(
            scale=2.4,
            detail=2.0,
            offset=tuple(rng.uniform(-100.0, 100.0) for _ in range(3)),
        )
        ramp = palette_ramp(noise, diffuse, dominant_colors)
        color_output = ramp.outputs["Color"]
    else:
        if (
            detail_image_path is None
            or apple_name is None
            or not dominant_colors
        ):
            raise ValueError("Base/detail images, an apple variety, and dominant colors are required.")
        uv = coordinates.outputs["UV"]

        base_image = bpy.data.images.load(str(base_image_path), check_existing=False)
        base_image.colorspace_settings.name = "sRGB"
        base_texture = nodes.new("ShaderNodeTexImage")
        base_texture.image = base_image
        links.new(uv, base_texture.inputs["Vector"])

        detail_image = bpy.data.images.load(str(detail_image_path), check_existing=False)
        detail_image.colorspace_settings.name = "Non-Color"
        detail_texture = nodes.new("ShaderNodeTexImage")
        detail_texture.image = detail_image
        links.new(uv, detail_texture.inputs["Vector"])

        base_noise_node, base_noise_vector = noise_vector(
            scale=2.4,
            detail=2.0,
            offset=tuple(rng.uniform(-100.0, 100.0) for _ in range(3)),
        )
        detail_noise_node, detail_noise_vector = noise_vector(
            scale=110.0,
            detail=1.0,
            offset=tuple(rng.uniform(-100.0, 100.0) for _ in range(3)),
        )
        del detail_noise_node
        diffuse = average_color if average_color is not None else average_colors(apple_name)[1]
        ramp = palette_ramp(base_noise_node, diffuse, dominant_colors)
        palette_mix = nodes.new("ShaderNodeMixRGB")
        palette_mix.blend_type = "MIX"
        palette_mix.inputs["Fac"].default_value = 0.18
        links.new(base_texture.outputs["Color"], palette_mix.inputs["Color1"])
        links.new(ramp.outputs["Color"], palette_mix.inputs["Color2"])

        base_perturbation = nodes.new("ShaderNodeVectorMath")
        base_perturbation.operation = "MULTIPLY"
        base_perturbation.inputs[1].default_value = (base_noise, base_noise, base_noise)
        links.new(base_noise_vector, base_perturbation.inputs[0])
        base_layer = nodes.new("ShaderNodeVectorMath")
        base_layer.operation = "ADD"
        links.new(palette_mix.outputs["Color"], base_layer.inputs[0])
        links.new(base_perturbation.outputs["Vector"], base_layer.inputs[1])

        detail_center = nodes.new("ShaderNodeVectorMath")
        detail_center.operation = "SUBTRACT"
        detail_center.inputs[1].default_value = (0.5, 0.5, 0.5)
        links.new(detail_texture.outputs["Color"], detail_center.inputs[0])
        detail_perturbation = nodes.new("ShaderNodeVectorMath")
        detail_perturbation.operation = "MULTIPLY"
        detail_perturbation.inputs[1].default_value = (
            detail_noise,
            detail_noise,
            detail_noise,
        )
        links.new(detail_noise_vector, detail_perturbation.inputs[0])
        detail_output = nodes.new("ShaderNodeVectorMath")
        detail_output.operation = "ADD"
        links.new(detail_center.outputs["Vector"], detail_output.inputs[0])
        links.new(detail_perturbation.outputs["Vector"], detail_output.inputs[1])

        color = nodes.new("ShaderNodeVectorMath")
        color.operation = "ADD"
        links.new(base_layer.outputs["Vector"], color.inputs[0])
        links.new(detail_output.outputs["Vector"], color.inputs[1])
        color_output = color.outputs["Vector"]

    links.new(color_output, emission.inputs["Color"])
    image = bpy.data.images.new(
        name="BakedAppleTexture",
        width=width,
        height=height,
        alpha=False,
    )
    image_node = nodes.new("ShaderNodeTexImage")
    image_node.image = image
    nodes.active = image_node
    for node in nodes:
        node.select = node == image_node

    obj.data.materials.clear()
    obj.data.materials.append(material)
    for polygon in obj.data.polygons:
        polygon.material_index = 0
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="EMIT")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.filepath_raw = str(output_path)
    image.file_format = "PNG" if output_path.suffix.lower() == ".png" else "JPEG"
    image.save()


def _reconstruct_base_layer_in_blender(
    mesh_path: Path,
    output_path: Path,
    width: int,
    height: int,
    parameter_path: Path,
) -> None:
    import bpy

    parameters = json.loads(parameter_path.read_text(encoding="utf-8"))
    if parameters.get("format_version") != DATA_FORMAT_VERSION:
        raise ValueError(f"Unsupported reconstruction parameter format: {parameter_path}")

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.bake_type = "EMIT"
    scene.render.bake.use_clear = True
    for obj in list(scene.objects):
        if obj.type == "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)

    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(
        filepath=str(mesh_path),
        use_split_objects=False,
        use_split_groups=False,
    )
    imported = [
        obj for obj in bpy.data.objects
        if obj not in before and obj.type == "MESH" and obj.data.polygons
    ]
    if len(imported) != 1:
        raise ValueError(f"Expected one nonempty mesh in {mesh_path}; found {len(imported)}.")
    obj = imported[0]
    if not obj.data.uv_layers:
        raise ValueError(f"Mesh has no UV coordinates: {mesh_path}")

    material = bpy.data.materials.new(name="ReconstructedAppleBase")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    links = material.node_tree.links
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    coordinates = nodes.new("ShaderNodeTexCoord")
    generated = coordinates.outputs["Generated"]
    separate = nodes.new("ShaderNodeSeparateXYZ")
    links.new(generated, separate.inputs["Vector"])

    def color_ramp(stops: Sequence[Sequence[Any]], interpolation: str) -> Any:
        node = nodes.new("ShaderNodeValToRGB")
        node.color_ramp.interpolation = interpolation
        elements = node.color_ramp.elements
        for index, (position, color) in enumerate(stops):
            rgba = tuple(color) + (1.0,) if len(color) == 3 else tuple(color)
            if index == 0:
                element = elements[0]
            elif index == len(stops) - 1:
                element = elements[1]
            else:
                element = elements.new(position)
            element.position = position
            element.color = rgba
        return node

    vertical_coordinates = nodes.new("ShaderNodeCombineXYZ")
    links.new(separate.outputs["Y"], vertical_coordinates.inputs["X"])
    vertical_gradient = nodes.new("ShaderNodeTexGradient")
    vertical_gradient.gradient_type = parameters["vertical_gradient"]["type"]
    links.new(vertical_coordinates.outputs["Vector"], vertical_gradient.inputs["Vector"])
    vertical_ramp = color_ramp(
        parameters["vertical_gradient"]["stops"],
        parameters["vertical_gradient"]["ramp_interpolation"],
    )
    links.new(vertical_gradient.outputs["Fac"], vertical_ramp.inputs["Fac"])

    centered = nodes.new("ShaderNodeVectorMath")
    centered.operation = "SUBTRACT"
    centered.inputs[1].default_value = (0.5, 0.5, 0.5)
    links.new(generated, centered.inputs[0])
    centered_separate = nodes.new("ShaderNodeSeparateXYZ")
    links.new(centered.outputs["Vector"], centered_separate.inputs["Vector"])
    radial_coordinates = nodes.new("ShaderNodeCombineXYZ")
    links.new(centered_separate.outputs["X"], radial_coordinates.inputs["X"])
    links.new(centered_separate.outputs["Z"], radial_coordinates.inputs["Y"])
    radial_gradient = nodes.new("ShaderNodeTexGradient")
    radial_gradient.gradient_type = parameters["radial_gradient"]["type"]
    links.new(radial_coordinates.outputs["Vector"], radial_gradient.inputs["Vector"])
    radial_ramp = color_ramp(
        parameters["radial_gradient"]["stops"],
        parameters["radial_gradient"]["ramp_interpolation"],
    )
    links.new(radial_gradient.outputs["Fac"], radial_ramp.inputs["Fac"])
    radial_mix = nodes.new("ShaderNodeMixRGB")
    radial_mix.blend_type = "MIX"
    radial_mix.inputs["Fac"].default_value = parameters["radial_gradient"]["mix_factor"]
    links.new(vertical_ramp.outputs["Color"], radial_mix.inputs["Color1"])
    links.new(radial_ramp.outputs["Color"], radial_mix.inputs["Color2"])

    highlight_settings = parameters["highlight_gradient"]
    highlight_coordinates = nodes.new("ShaderNodeVectorMath")
    highlight_coordinates.operation = "SUBTRACT"
    highlight_coordinates.inputs[1].default_value = tuple(highlight_settings["center"])
    links.new(generated, highlight_coordinates.inputs[0])
    highlight_scale = nodes.new("ShaderNodeVectorMath")
    highlight_scale.operation = "MULTIPLY"
    highlight_scale.inputs[1].default_value = tuple(highlight_settings["scale"])
    links.new(highlight_coordinates.outputs["Vector"], highlight_scale.inputs[0])
    highlight_gradient = nodes.new("ShaderNodeTexGradient")
    highlight_gradient.gradient_type = highlight_settings["type"]
    links.new(highlight_scale.outputs["Vector"], highlight_gradient.inputs["Vector"])
    mask_stops = [
        [position, [value, value, value, 1.0]]
        for position, value in highlight_settings["mask_stops"]
    ]
    highlight_mask = color_ramp(mask_stops, highlight_settings["mask_interpolation"])
    links.new(highlight_gradient.outputs["Fac"], highlight_mask.inputs["Fac"])
    highlight_factor = nodes.new("ShaderNodeMath")
    highlight_factor.operation = "MULTIPLY"
    highlight_factor.inputs[1].default_value = highlight_settings["mix_factor"]
    links.new(highlight_mask.outputs["Color"], highlight_factor.inputs[0])
    highlight_mix = nodes.new("ShaderNodeMixRGB")
    highlight_mix.blend_type = "MIX"
    highlight_mix.inputs["Color2"].default_value = tuple(highlight_settings["color"]) + (1.0,)
    links.new(radial_mix.outputs["Color"], highlight_mix.inputs["Color1"])
    links.new(highlight_factor.outputs["Value"], highlight_mix.inputs["Fac"])
    links.new(highlight_mix.outputs["Color"], emission.inputs["Color"])

    image = bpy.data.images.new(
        name="ReconstructedBaseTexture",
        width=width,
        height=height,
        alpha=False,
    )
    image_node = nodes.new("ShaderNodeTexImage")
    image_node.image = image
    nodes.active = image_node
    for node in nodes:
        node.select = node == image_node

    obj.data.materials.clear()
    obj.data.materials.append(material)
    for polygon in obj.data.polygons:
        polygon.material_index = 0
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="EMIT")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.filepath_raw = str(output_path)
    image.file_format = "JPEG"
    image.save()


def _render_in_blender(mesh_path: Path, texture_paths: Sequence[Path], output_dir: Path) -> None:
    import bpy
    from mathutils import Vector

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 320
    scene.render.resolution_y = 320
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False

    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.wm.obj_import(
        filepath=str(mesh_path),
        use_split_objects=False,
        use_split_groups=False,
    )
    meshes = [obj for obj in scene.objects if obj.type == "MESH" and obj.data.polygons]
    if len(meshes) != 1:
        raise ValueError(f"Expected one nonempty mesh in {mesh_path}; found {len(meshes)}.")
    obj = meshes[0]
    if not obj.data.uv_layers:
        raise ValueError(f"Mesh has no UV coordinates: {mesh_path}")

    world_vertices = [obj.matrix_world @ vertex.co for vertex in obj.data.vertices]
    minimum = Vector(tuple(min(vertex[axis] for vertex in world_vertices) for axis in range(3)))
    maximum = Vector(tuple(max(vertex[axis] for vertex in world_vertices) for axis in range(3)))
    center = (minimum + maximum) / 2
    radius = max((vertex - center).length for vertex in world_vertices)
    if radius <= 0:
        raise ValueError(f"Mesh has no spatial extent: {mesh_path}")

    camera_data = bpy.data.cameras.new("TexturePreviewCamera")
    camera = bpy.data.objects.new("TexturePreviewCamera", camera_data)
    scene.collection.objects.link(camera)
    direction = Vector((3.0, -4.0, 2.5)).normalized()
    camera.location = center + direction * radius * 4.0
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = radius * 2.8
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera

    world = bpy.data.worlds.new("TexturePreviewWorld")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.12, 0.12, 0.12, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.5
    scene.world = world

    for name, location, energy, size in (
        ("Key", center + Vector((radius * 3, -radius * 4, radius * 5)), 500, radius * 3),
        ("Fill", center + Vector((-radius * 4, -radius * 2, radius * 2)), 250, radius * 4),
    ):
        light_data = bpy.data.lights.new(name, type="AREA")
        light_data.energy = energy
        light_data.shape = "DISK"
        light_data.size = size
        light = bpy.data.objects.new(name, light_data)
        scene.collection.objects.link(light)
        light.location = location
        light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()

    material = bpy.data.materials.new(name="TexturePreviewMaterial")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    principled = nodes.get("Principled BSDF")
    texture = nodes.new("ShaderNodeTexImage")
    links = material.node_tree.links
    links.new(texture.outputs["Color"], principled.inputs["Base Color"])
    principled.inputs["Roughness"].default_value = 0.55
    obj.data.materials.clear()
    obj.data.materials.append(material)
    for polygon in obj.data.polygons:
        polygon.material_index = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    for index, texture_path in enumerate(texture_paths):
        texture.image = bpy.data.images.load(str(texture_path), check_existing=False)
        scene.render.filepath = str(output_dir / f"preview_{index:04d}.png")
        bpy.ops.render.render(write_still=True)


def _run_blender_worker(arguments: Sequence[str]) -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="job", required=True)
    base = subparsers.add_parser("base")
    base.add_argument("mesh", type=Path)
    base.add_argument("output", type=Path)
    base.add_argument("apple_name")
    base.add_argument("width", type=int)
    base.add_argument("height", type=int)
    base.add_argument("dominant_colors", type=json.loads)
    variation = subparsers.add_parser("variation")
    variation.add_argument("mesh", type=Path)
    variation.add_argument("output", type=Path)
    variation.add_argument("base_image", type=Path)
    variation.add_argument("detail_image", type=Path)
    variation.add_argument("width", type=int)
    variation.add_argument("height", type=int)
    variation.add_argument("seed", type=int)
    variation.add_argument("base_noise", type=float)
    variation.add_argument("detail_noise", type=float)
    variation.add_argument("apple_name")
    variation.add_argument("dominant_colors", type=json.loads)
    variation.add_argument("average_color", type=json.loads)
    reconstruct = subparsers.add_parser("reconstruct")
    reconstruct.add_argument("mesh", type=Path)
    reconstruct.add_argument("output", type=Path)
    reconstruct.add_argument("width", type=int)
    reconstruct.add_argument("height", type=int)
    reconstruct.add_argument("parameters", type=Path)
    preview = subparsers.add_parser("preview")
    preview.add_argument("mesh", type=Path)
    preview.add_argument("output_dir", type=Path)
    preview.add_argument("textures", type=Path, nargs="+")
    args = parser.parse_args(arguments)

    if args.job == "base":
        _bake_procedural_texture_in_blender(
            args.mesh,
            args.output,
            args.width,
            args.height,
            apple_name=args.apple_name,
            dominant_colors=args.dominant_colors,
        )
    elif args.job == "variation":
        _bake_procedural_texture_in_blender(
            args.mesh,
            args.output,
            args.width,
            args.height,
            apple_name=args.apple_name,
            dominant_colors=args.dominant_colors,
            average_color=args.average_color,
            base_image_path=args.base_image,
            detail_image_path=args.detail_image,
            seed=args.seed,
            base_noise=args.base_noise,
            detail_noise=args.detail_noise,
        )
    elif args.job == "preview":
        _render_in_blender(args.mesh, args.textures, args.output_dir)
    elif args.job == "reconstruct":
        _reconstruct_base_layer_in_blender(
            args.mesh,
            args.output,
            args.width,
            args.height,
            args.parameters,
        )


def main(arguments: Sequence[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__)

    root_dir = "/Users/cindygrimm/PycharmProjects/data/ScannedModels/ProsserEnvyApples"
    canonical_dir = "./DataCanonical/apple_fullres.obj"

    parser.add_argument("--root-dir", nargs="?", default=root_dir, type=str)
    parser.add_argument("--texture_dir", nargs="?", default="PaddedTexture", type=Path, help="Directory containing apple texture maps.")
    parser.add_argument("--mesh", type=Path, default=canonical_dir, help="Canonical apple OBJ mesh.")
    parser.add_argument("--output-dir", nargs="?", default="VariationTexture", type=Path, help="Directory for baked maps and the comparison image.")
    parser.add_argument("--variations", type=int, default=3, help="Variations to make per input texture.")
    parser.add_argument(
        "--n-color-clusters",
        type=int,
        required=True,
        default=20,
        help="Number of dominant non-black colors to extract from each texture map.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed used for reproducible noise variations.")
    parser.add_argument("--base-size", type=int, default=DEFAULT_BASE_SIZE, help="Resolution of base-color maps.")
    parser.add_argument("--blender", nargs="?", default="/Applications/Blender.app/Contents/MacOS/Blender", help="Path to the Blender executable.")
    preparation = parser.add_mutually_exclusive_group()
    preparation.add_argument(
        "--analyze-only",
        action="store_true",
        help="Cluster textures and save dominant-color JSON and grid without baking.",
    )
    preparation.add_argument(
        "--prepare-data-only",
        action="store_true",
        help="Save reusable per-texture layers and noise metadata without baking.",
    )
    args = parser.parse_args(arguments)
    texture_dir = Path(args.root_dir) / args.texture_dir
    output_dir = Path(args.root_dir) / args.output_dir
    if args.analyze_only or args.prepare_data_only:
        textures = _texture_files(texture_dir)
        cache_path = output_dir / "dominant_colors.json"
        if args.analyze_only or not cache_path.is_file():
            analyze_texture_directory(texture_dir, args.n_color_clusters, cache_path)
        palettes = load_dominant_color_data(
            cache_path, texture_dir, args.n_color_clusters
        )
        create_dominant_color_grid(palettes, output_dir / "dominant_colors.png")
        if args.analyze_only:
            return []
        for texture_index, texture in enumerate(textures):
            prepare_texture_variation_data(
                texture,
                output_dir / "texture_data" / texture.name,
                palettes[texture],
                seed=args.seed + texture_index * max(args.variations, 1),
            )
        return []
    return process_texture_directory(
        texture_dir=texture_dir,
        n_color_clusters=args.n_color_clusters,
        mesh_path=Path(args.mesh),
        output_dir=output_dir,
        variation_count=args.variations,
        seed=args.seed,
        blender=args.blender,
        base_size=args.base_size,
    )


if __name__ == "__main__":
    if "--" in sys.argv:
        _run_blender_worker(sys.argv[sys.argv.index("--") + 1 :])
    else:
        main()
