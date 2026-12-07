"""Extract a spherical base-color texture from a canonically UV-mapped OBJ.

The output directory receives ``<input>_base_clusters.npz`` (spherical
centers, RGB colors in [0, 1], and per-pixel labels) and a textured canonical
OBJ, MTL, and PNG named ``<input>_base_coat``. The input texture must use the
same UV layout as the canonical map.
"""

import numpy as np
from scipy.interpolate import SmoothSphereBivariateSpline
from scipy.cluster.vq import kmeans2, vq
from pathlib import Path
import argparse
import shlex
from PIL import Image
from filename_fixing import write_material_file
from obj_geometry import read_obj, read_texture, write_obj
from uv_texture import _CAP_CENTERS, _CAP_RADIUS


def example_usage():
    # 1. Generate 200 random scattered points on the sphere
    rng = np.random.default_rng(42)
    theta = rng.uniform(0.05, np.pi - 0.05, 200)
    phi = rng.uniform(0, 2 * np.pi, 200)
    values = np.cos(theta) + 0.1 * rng.normal(size=200)  # Noisy observations

    # 2. Fit smoothing spline (adjust `s` based on noise level; larger s = smoother)
    spline = SmoothSphereBivariateSpline(theta, phi, values, s=2.0)

    # 3. Evaluate at specific query points using .ev()
    query_theta = np.array([np.pi / 4, np.pi / 2])
    query_phi = np.array([0.0, np.pi])
    predicted_values = spline.ev(query_theta, query_phi)


def cartesian_to_spherical(x, y, z):
    """Convert unit sphere Cartesian coordinates (x, y, z) to longitude and colatitude.

    Parameters
    ----------
    x, y, z : array_like
        Cartesian coordinates on a unit sphere (x^2 + y^2 + z^2 = 1).

    Returns
    -------
    theta : ndarray
        Longitude in radians, in the range [0, 2*pi).
    phi : ndarray
        Colatitude in radians, in the range [0, pi].
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    phi = np.arccos(np.clip(y, -1.0, 1.0))

    # Map arctan2 output from [-pi, pi] to [0, 2*pi)
    theta = np.mod(np.arctan2(z, x), 2 * np.pi)

    return theta, phi


def _sphere_map(canonical_path: Path):
    """Load project_surface's longitude/raw-y colatitude map and its UV mask."""
    mapping_path = canonical_path.with_name(canonical_path.stem + "_uv_map.npy")
    mapping = np.load(mapping_path, allow_pickle=False)
    if mapping.ndim != 3 or mapping.shape[2] < 2 or min(mapping.shape[:2]) < 2:
        raise ValueError(f"Expected an H x W x 3 spherical map in {mapping_path}.")
    if not np.isfinite(mapping).all():
        raise ValueError(f"Non-finite spherical coordinates in {mapping_path}.")

    vertices = read_obj(canonical_path)[0]
    radii = np.linalg.norm(vertices, axis=1)
    radius = float(np.median(radii))
    if radius <= 0 or not np.allclose(radii, radius, rtol=1e-4, atol=1e-7):
        raise ValueError("The canonical mesh must be a sphere centered at the origin.")

    height, width = mapping.shape[:2]
    u = np.linspace(0.0, 1.0, width)[None, :]
    v = np.linspace(1.0, 0.0, height)[:, None]
    valid = np.abs(u - 0.5) + np.abs(v - 0.5) <= 0.5
    for center in _CAP_CENTERS:
        valid |= (u - center[0]) ** 2 + (v - center[1]) ** 2 <= _CAP_RADIUS ** 2
    longitude = np.mod(mapping[..., 0], 2 * np.pi)
    colatitude = np.arccos(np.clip(np.cos(mapping[..., 1]) / radius, -1.0, 1.0))
    return longitude, colatitude, valid


def _cluster_path(input_path: Path, output_path: Path) -> Path:
    return output_path / f"{input_path.stem}_base_clusters.npz"


def kmeans_base_coat(input_path: Path, output_path: Path, canonical_path: Path, n_colors: int):
    """Cluster RGB and unit-sphere positions, retaining labels for spline fitting.

    Spatial coordinates and RGB channels are each expressed on a unit scale;
    Cartesian positions avoid a discontinuity at the longitude seam.
    """
    if isinstance(n_colors, bool) or not isinstance(n_colors, int) or n_colors < 1:
        raise ValueError("n_colors must be a positive integer.")
    longitude, colatitude, valid = _sphere_map(canonical_path)
    material = read_obj(input_path)[-1]
    texture = read_texture(input_path.parent / material)
    with Image.open(texture) as image:
        pixels = np.asarray(image.convert("RGB"))
    height, width = longitude.shape
    rows = np.rint(np.linspace(0, pixels.shape[0] - 1, height)).astype(int)
    columns = np.rint(np.linspace(0, pixels.shape[1] - 1, width)).astype(int)
    colors = pixels[rows[:, None], columns[None, :]][valid].astype(float) / 255.0
    lon, lat = longitude[valid], colatitude[valid]
    points = np.column_stack((np.sin(lat) * np.cos(lon), np.cos(lat),
                              np.sin(lat) * np.sin(lon), colors))
    if len(points) < n_colors:
        raise ValueError(f"Cannot fit {n_colors} clusters to {len(points)} mapped pixels.")
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), min(len(points), 50000), replace=False)]
    centers, _ = kmeans2(sample, n_colors, iter=50, minit="++", missing="raise", seed=0)
    labels, _ = vq(points, centers)
    lengths = np.linalg.norm(centers[:, :3], axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError("A cluster has no well-defined spherical center.")
    directions = centers[:, :3] / lengths[:, None]
    center_lon, center_lat = cartesian_to_spherical(*directions.T)
    label_map = np.full(valid.shape, -1, dtype=np.int32)
    label_map[valid] = labels
    output_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(_cluster_path(input_path, output_path),
                        longitude=center_lon, colatitude=center_lat,
                        colors=centers[:, 3:], labels=label_map)


def create_base_coat(input_path: Path, output_path: Path, canonical_path: Path, image_size: int):
    """Fit spherical RGB splines to the clustered pixels and texture the canonical mesh."""
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 2:
        raise ValueError("image_size must be an integer of at least 2.")
    longitude, colatitude, valid = _sphere_map(canonical_path)
    with np.load(_cluster_path(input_path, output_path), allow_pickle=False) as clusters:
        colors = clusters["colors"]
        labels = clusters["labels"]
    if labels.shape != valid.shape or not np.array_equal(labels >= 0, valid):
        raise ValueError("Cluster labels do not match the canonical UV map.")
    if colors.ndim != 2 or colors.shape[1] != 3 or not np.isfinite(colors).all():
        raise ValueError("Cluster colors must be finite RGB values.")
    if np.any(labels[valid] >= len(colors)):
        raise ValueError("Cluster labels refer to missing colors.")

    lat, lon = colatitude[valid], longitude[valid]
    values = colors[labels[valid]]
    rng = np.random.default_rng(0)
    selection = rng.choice(len(lat), min(len(lat), 4000), replace=False)
    if len(selection) < 16:
        raise ValueError("At least 16 mapped pixels are required to fit a spherical spline.")
    lat_samples = np.clip(lat[selection], 1e-8, np.pi - 1e-8)
    lon_samples = lon[selection]
    rows = np.rint(np.linspace(0, valid.shape[0] - 1, image_size)).astype(int)
    columns = np.rint(np.linspace(0, valid.shape[1] - 1, image_size)).astype(int)
    out_valid = valid[rows[:, None], columns[None, :]]
    out_lat = colatitude[rows[:, None], columns[None, :]][out_valid]
    out_lon = longitude[rows[:, None], columns[None, :]][out_valid]
    result = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    for channel in range(3):
        spline = SmoothSphereBivariateSpline(
            lat_samples, lon_samples, values[selection, channel], s=len(selection) * 0.01
        )
        result[..., channel][out_valid] = np.rint(
            np.clip(spline.ev(out_lat, out_lon), 0.0, 1.0) * 255
        ).astype(np.uint8)

    stem = f"{input_path.stem}_base_coat"
    image_path = output_path / f"{stem}.png"
    material_path = output_path / f"{stem}.mtl"
    Image.fromarray(result).save(image_path)
    write_material_file(material_path, shlex.quote(image_path.name))
    vertices, uvs, _, normals, faces, uv_faces, normal_faces, _ = read_obj(canonical_path)
    write_obj(output_path / f"{stem}.obj", vertices, uvs, normals, faces, uv_faces,
              np.asarray(normal_faces), stem, shlex.quote(material_path.name), b_calc_normals=False)



def create_detail_texture(input_path: Path, output_path: Path, canonical_path: Path, image_size: int):
    """ Subtract the base coat from the input texture to create a detail texture.
    Do this at several different resolutions to create a detail texture pyramid."""
    # Read in the input texture and the base coat
    input_image = np.array(Image.open(input_path))
    base_coat_image = np.array(Image.open(output_path / f"{input_path.stem}_base_coat.png"))

    # Build a Gaussian image pyramid from the detail texture by repeatedly filtering
    # and downsampling the image.
    pyramid = [input_image.astype(np.float32)]
    current_image = input_image.astype(np.float32)
    while current_image.shape[0] > base_coat_image.shape[0]:
        new_size = (current_image.shape[1] // 2, current_image.shape[0] // 2)
        current_image = Image.fromarray(current_image.astype(np.uint8))
        current_image = current_image.resize(new_size, resample=Image.Resampling.LANCZOS)
        current_image = np.array(current_image).astype(np.float32)
        pyramid.append(current_image)

    # Create a detail image pyramid by subtracting the inflated base coat from each level of the pyramid
    detail_pyramid = []
    for level in pyramid:
        detail_level = level - base_coat_image.astype(np.float32)
        detail_level = np.clip(detail_level, 0, 255).astype(np.uint8)
        detail_pyramid.append(detail_level)

        # Inflate the base coat plus the current detail to the next level for the next detail image
        base_coat_image = detail_level.astype(np.float32) + base_coat_image.astype(np.float32)
        base_coat_image = np.clip(base_coat_image, 0, 255).astype(np.uint8)

    # Subtract the base coat from the lowest resolution image in the pyramid to create the detail texture
    detail_texture = pyramid[-1] - base_coat_image.astype(np.float32)
    detail_texture = np.clip(detail_texture, 0, 255).astype(np.uint8)

    # Save the detail texture
    detail_texture_path = output_path / f"{input_path.stem}_detail.png"
    Image.fromarray(detail_texture).save(detail_texture_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default="/Users/cindygrimm/PycharmProjects/data/ScannedModels/ProsserEnvyApples/", help="Directory the paths are relative to")
    parser.add_argument("--input-path", default=Path("BlenderRebaked/Envy_001_FullRes.obj"), type=Path)
    parser.add_argument("--output-path", default=Path("TextureBase/"), type=Path)
    parser.add_argument("--input_canonical", default=Path("./DataCanonical/apple_fullres.obj"), type=Path)
    parser.add_argument("--image-size", default=512, type=int)
    parser.add_argument("--n-colors", default=30, type=int)
    args = parser.parse_args()

    kmeans_base_coat(input_path=args.root_dir / args.input_path, 
                     output_path=args.root_dir / args.output_path, 
                     canonical_path=args.input_canonical, 
                     n_colors=args.n_colors)
    create_base_coat(input_path=args.root_dir / args.input_path, 
                     output_path=args.root_dir / args.output_path, 
                     canonical_path=args.input_canonical, 
                     image_size=args.image_size)

if __name__ == "__main__":
    main()
