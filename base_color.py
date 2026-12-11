"""Extract a spherical base-color texture from a canonically UV-mapped OBJ.

Downsample the original texture map image and find a handful of colors that approximate that smoothed image.
The base color function is defined on the sphere (co-latitude and longitude coordinates) as a scattered
data interpolation. The function takes in a point on the sphere and outputs a color.
The function itself is defined as a list of spherical locations with colors.

To create the initial base color mapping, use kmeans to cluster the lat, long, r,g,b values (the lat-long values
come from mapping the u,v coordinates in the texture map to the sphere)

After kmeans run a few rounds of fmin optimization, alternating between moving the lat-long locations and adjusting
the color values. Minimize the error between the reconstructed color and the actual down-sampled texture map.

The other set of routines here create an image pyramid from the original texture image, saving the detail images.
The bottom-most level (128x128) is further blurred a bit to create the 128x128 detail image.

To reconstruct the texture map, create the base color image (128x128) then upsample, adding the detail image back
in again.

Noise in this process can be added in two ways: Adding noise to the locations and/or colors of the base color function
and adding noise to the detail image

Since the only part of this that's really slow is the base color function creation, that is the only part that is
pre-computed and stored.
"""

from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.interpolate import SmoothSphereBivariateSpline
from scipy.cluster.vq import kmeans2, vq
from scipy.spatial.transform import Rotation
from scipy.optimize import fmin
from pathlib import Path
import argparse
import shlex
import warnings
from PIL import Image, ImageFilter
from filename_fixing import write_material_file
from obj_geometry import read_obj, read_texture, write_obj
from pad_texture_maps import light_weight_pad
from project_surface import texure_map_labels   


def example_usage():
    """" This is the general format for a co-lat/long parameterization/interpolation function - just keeping here
    for reference"""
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


def _sphere_map(canonical_path: Path, size: int | None = None):
    """Load project_surface's longitude/raw-y colatitude map and its UV mask.
    These are pre-computed in project_surface and stored in DataCanonical in the source code repository
    The size selects the stored ``<stem>_<size>_uv_map.npy`` variant."""
    suffix = "" if size is None else f"_{size}"
    mapping_path = canonical_path.with_name(f"{canonical_path.stem}{suffix}_uv_map.npy")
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
    longitude = np.mod(mapping[..., 0], 2 * np.pi)
    colatitude = np.arccos(np.clip(np.cos(mapping[..., 1]) / radius, -1.0, 1.0))
    valid = np.ones_like(longitude, dtype=bool)
    return longitude, colatitude, valid


def _cluster_path(input_path: Path) -> Path:
    return input_path.parent.parent / "TextureBase" / f"{input_path.stem}_base_clusters.npz"


class BaseClusters(NamedTuple):
    """Cluster colatitude/longitude positions, RGB colors, and UV labels.

    Position deviations are Cartesian XYZ; color deviations are RGB.
    """

    positions: np.ndarray
    colors: np.ndarray
    labels: np.ndarray
    position_std: np.ndarray | None
    color_std: np.ndarray | None
    reference_positions: np.ndarray | None = None

    def write(self, path: Path) -> None:
        """Save spherical positions, their RGB colors, and cluster deviations."""
        self._validate()
        arrays = {
            "labels": self.labels,
            "longitude": self.positions[:, 1],
            "colatitude": self.positions[:, 0],
            "colors": self.colors,
        }
        if self.position_std is not None and self.color_std is not None:
            arrays["position_std"] = self.position_std
            arrays["color_std"] = self.color_std
        if self.reference_positions is not None:
            arrays["reference_positions"] = self.reference_positions
        np.savez_compressed(path, **arrays)

    @classmethod
    def read(cls, path: Path) -> "BaseClusters":
        """Load clusters from the spherical fields in current or older archives."""
        with np.load(path, allow_pickle=False) as archive:
            labels = archive["labels"]
            positions = np.column_stack((archive["colatitude"], archive["longitude"]))
            colors = archive["colors"]
            if "position_std" in archive and "color_std" in archive:
                position_std = archive["position_std"]
                color_std = archive["color_std"]
            else:
                position_std = color_std = None
            reference_positions = archive["reference_positions"] if "reference_positions" in archive else None
        clusters = cls(positions, colors, labels, position_std, color_std, reference_positions)
        clusters._validate()
        return clusters

    def _validate(self) -> None:
        if self.positions.ndim != 2 or self.positions.shape[1] != 2:
            raise ValueError("Cluster positions must have colatitude and longitude components.")
        if self.colors.shape != (len(self.positions), 3):
            raise ValueError("Each cluster position must have an RGB color.")
        if (self.position_std is None) != (self.color_std is None):
            raise ValueError("Both position and color deviations must be provided.")
        if self.position_std is not None and self.color_std is not None:
            if self.position_std.shape != self.colors.shape or self.color_std.shape != self.colors.shape:
                raise ValueError("Cluster deviations must have three components per cluster.")
        if self.reference_positions is not None and self.reference_positions.shape != self.positions.shape:
            raise ValueError("Reference positions must match the cluster positions' shape.")


def _spherical_directions(positions: np.ndarray) -> np.ndarray:
    colatitude, longitude = positions.T
    return np.column_stack((np.sin(colatitude) * np.cos(longitude),
                            np.cos(colatitude),
                            np.sin(colatitude) * np.sin(longitude)))


def _unpack_cluster_parameters(parameters: np.ndarray, clusters: BaseClusters) -> BaseClusters:
    count = len(clusters.positions)
    positions = parameters[:count * 2].reshape(count, 2).copy()
    positions[:, 0] = np.clip(positions[:, 0], 0, np.pi)
    positions[:, 1] = np.mod(positions[:, 1], 2 * np.pi)
    colors = np.clip(parameters[count * 2:].reshape(count, 3), 0, 1)
    return clusters._replace(positions=positions, colors=colors)


def _cluster_fit_error(parameters: np.ndarray, clusters: BaseClusters,
                       sample_lat: np.ndarray, sample_lon: np.ndarray, sample_labels: np.ndarray,
                       query_lat: np.ndarray, query_lon: np.ndarray, target: np.ndarray) -> float:
    """Mean squared RGB error between the target and the rendered base coat."""
    candidate = _unpack_cluster_parameters(parameters, clusters)
    try:
        predicted = _spline_colors(candidate, sample_lat, sample_lon, sample_labels,
                                   query_lat, query_lon)
    except ValueError:
        # Degenerate candidate the spline fit rejects; make the simplex move away
        return float("inf")
    return float(np.mean((predicted - target) ** 2))


def _optimize_clusters(base_origin: BaseClusters, image_match: np.ndarray,
                       canonical_path: Path = Path("./DataCanonical/apple_fullres.obj"),
                       maxfun: int = 3000) -> BaseClusters:
    """Optimize cluster positions and colors against an RGB image in [0, 255].

    The objective samples up to 1024 mapped pixels and uses the same spherical
    spline as the base-coat renderer. Cluster labels and deviations are retained.
    A RuntimeWarning is emitted if the evaluation limit is reached.
    """
    base_origin._validate()
    if len(base_origin.positions) == 0:
        raise ValueError("At least one cluster is required.")
    if not np.isfinite(base_origin.positions).all() or not np.isfinite(base_origin.colors).all():
        raise ValueError("Cluster positions and colors must be finite.")
    if isinstance(maxfun, bool) or not isinstance(maxfun, int) or maxfun < 1:
        raise ValueError("maxfun must be a positive integer.")
    longitude, colatitude, valid = _sphere_map(canonical_path, image_match.shape[0])
    if base_origin.labels.shape != valid.shape or not np.array_equal(base_origin.labels >= 0, valid):
        raise ValueError("Cluster labels do not match the canonical UV map.")
    if np.any(base_origin.labels[valid] >= len(base_origin.positions)):
        raise ValueError("Cluster labels refer to missing colors.")
    reference = base_origin.reference_positions
    if reference is None:
        reference = base_origin.positions.copy()
    if not np.isfinite(reference).all():
        raise ValueError("Cluster reference positions must be finite.")
    clusters = base_origin._replace(reference_positions=reference)
    lat, lon, labels = _spline_samples(clusters, longitude, colatitude, valid)
    image_res = image_match.shape[0]
    rows = np.rint(np.linspace(0, image_match.shape[0] - 1, image_res)).astype(int)
    columns = np.rint(np.linspace(0, image_match.shape[1] - 1, image_res)).astype(int)
    colors = image_match[rows[:, None], columns[None, :]][valid].astype(float) / 255.0
    target = image_match[rows[:, None], columns[None, :]][valid].astype(float) / 255.0
    query = np.random.default_rng(1).choice(len(target), min(len(target), 1024), replace=False)
    parameters = np.concatenate((clusters.positions.ravel(), clusters.colors.ravel()))
    steps = np.concatenate((np.full(clusters.positions.size, 0.1),
                            np.full(clusters.colors.size, 0.05)))
    fit_args = (clusters, lat, lon, labels, colatitude[valid][query], longitude[valid][query], target[query])

    def subset_error(subset: np.ndarray, indices: np.ndarray, full: np.ndarray) -> float:
        trial = full.copy()
        trial[indices] = subset
        return _cluster_fit_error(trial, *fit_args)

    position_indices = np.arange(clusters.positions.size)
    color_indices = np.arange(clusters.positions.size, parameters.size)
    converged = True
    print(f"Cluster fit mean error: {_cluster_fit_error(parameters, *fit_args):.6f}")
    n_loops = 3
    for loop in range(n_loops):
        # Alternate: positions only, then colors only
        for name, indices in (("positions", position_indices), ("colors", color_indices)):
            start = parameters[indices]
            simplex = np.tile(start, (len(start) + 1, 1))
            simplex[1:] += np.diag(steps[indices])
            result, _, _, _, status = fmin(
                subset_error, start, args=(indices, parameters),
                initial_simplex=simplex, maxfun=maxfun, maxiter=maxfun, full_output=True, disp=False
            )
            converged = converged and not status
            parameters[indices] = result
            error = _cluster_fit_error(parameters, *fit_args)
            print(f"Loop {loop + 1}/{n_loops} {name}: mean error {error:.6f}")
    if not converged:
        warnings.warn(f"Cluster optimization did not converge within {maxfun} evaluations.",
                      RuntimeWarning, stacklevel=2)
    return _unpack_cluster_parameters(parameters, clusters)


def kmeans_base_coat(input_path: Path, output_path: Path, canonical_path: Path, n_clusters: int, image_res: int):
    """Cluster RGB and unit-sphere positions, retaining labels for spline fitting.

    Spatial coordinates and RGB channels are each expressed on a unit scale;
    Cartesian positions avoid a discontinuity at the longitude seam.
    """
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 1:
        raise ValueError("n_clusters must be a positive integer.")
    longitude, colatitude, valid = _sphere_map(canonical_path, image_res)
    material = read_obj(input_path)[-1]
    texture = read_texture(input_path.parent / material)
    with Image.open(texture) as image:
        # Downsample the texture image to match the input image size
        image = image.resize((image_res, image_res), Image.LANCZOS)
        pixels = np.asarray(image.convert("RGB"))
    height, width = longitude.shape
    rows = np.rint(np.linspace(0, pixels.shape[0] - 1, image_res)).astype(int)
    columns = np.rint(np.linspace(0, pixels.shape[1] - 1, image_res)).astype(int)
    colors = pixels[rows[:, None], columns[None, :]][valid].astype(float) / 255.0
    lon, lat = longitude[valid], colatitude[valid]
    points = np.column_stack((np.sin(lat) * np.cos(lon), np.cos(lat),
                              np.sin(lat) * np.sin(lon), colors))
    if len(points) < n_clusters:
        raise ValueError(f"Cannot fit {n_clusters} clusters to {len(points)} mapped pixels.")
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), min(len(points), 50000), replace=False)]
    centers, _ = kmeans2(sample, n_clusters, iter=50, minit="++", missing="raise", seed=0)
    labels, _ = vq(points, centers)
    if np.any(np.bincount(labels, minlength=n_clusters) == 0):
        raise ValueError("K-means produced an empty cluster.")
    deviations = np.array([points[labels == index].std(axis=0) for index in range(n_clusters)])
    lengths = np.linalg.norm(centers[:, :3], axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError("A cluster has no well-defined spherical center.")
    longitude, colatitude = cartesian_to_spherical(*(centers[:, :3] / lengths[:, None]).T)
    label_map = np.full(valid.shape, -1, dtype=np.int32)
    label_map[valid] = labels
    clusters = BaseClusters(positions=np.column_stack((colatitude, longitude)),
                            colors=centers[:, 3:], labels=label_map,
                            position_std=deviations[:, :3], color_std=deviations[:, 3:])
    # Down sample the texture image to match the cluster resolution
    clusters_optimized = _optimize_clusters(base_origin=clusters,
                                            image_match=pixels,
                                            canonical_path=canonical_path)
                                            
    clusters_optimized.write(_cluster_path(input_path, output_path))


def _validate_noise(value: float, name: str):
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative fraction.")


def _spline_samples(clusters: BaseClusters, longitude: np.ndarray,
                    colatitude: np.ndarray, valid: np.ndarray):
    lat, lon, labels = colatitude[valid], longitude[valid], clusters.labels[valid]
    selection = np.random.default_rng(0).choice(len(lat), min(len(lat), 4000), replace=False)
    if len(selection) < 16:
        raise ValueError("At least 16 mapped pixels are required to fit a spherical spline.")
    return lat[selection], lon[selection], labels[selection]


def _spline_colors(clusters: BaseClusters, lat: np.ndarray, lon: np.ndarray,
                   labels: np.ndarray, query_lat: np.ndarray, query_lon: np.ndarray) -> np.ndarray:
    reference = clusters.reference_positions
    if reference is not None:
        old_directions = _spherical_directions(reference)
        new_directions = _spherical_directions(clusters.positions)
        points = _spherical_directions(np.column_stack((lat, lon)))
        for index, (old, new) in enumerate(zip(old_directions, new_directions)):
            axis = np.cross(old, new)
            sine = np.linalg.norm(axis)
            cosine = np.clip(np.dot(old, new), -1.0, 1.0)
            if sine < 1e-12:
                if cosine > 0:
                    continue
                axis = np.cross(old, np.eye(3)[np.argmin(np.abs(old))])
                sine = np.linalg.norm(axis)
                angle = np.pi
            else:
                angle = np.arctan2(sine, cosine)
            mask = labels == index
            points[mask] = Rotation.from_rotvec(axis * (angle / sine)).apply(points[mask])
        lon, lat = cartesian_to_spherical(*points.T)
    lat = np.clip(lat, 1e-8, np.pi - 1e-8)
    values = clusters.colors[labels]
    result = np.empty((len(query_lat), 3), dtype=float)
    for channel in range(3):
        spline = SmoothSphereBivariateSpline(
            lat, lon, values[:, channel], s=len(lat) * 0.01
        )
        result[:, channel] = np.clip(spline.ev(query_lat, query_lon), 0.0, 1.0)
    return result


def create_base_coat_image(input_path: Path, canonical_path: Path,
                           image_size: int, noise_pos: float = 0.0, noise_color: float = 0.0,
                           rng: np.random.Generator | None = None) -> np.ndarray:
    """Fit spherical RGB splines, optionally perturbing each saved cluster center."""
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 2:
        raise ValueError("image_size must be an integer of at least 2.")
    _validate_noise(noise_pos, "noise_pos")
    _validate_noise(noise_color, "noise_color")
    if rng is None:
        rng = np.random.default_rng()
    longitude, colatitude, valid = _sphere_map(canonical_path, image_size)
    clusters = BaseClusters.read(_cluster_path(input_path))
    colors = clusters.colors.copy()
    labels = clusters.labels
    if noise_pos or noise_color:
        if clusters.position_std is None or clusters.color_std is None:
            raise ValueError("Cluster deviations are missing; rerun kmeans_base_coat.")
        position_std = clusters.position_std
        color_std = clusters.color_std
    if labels.shape != valid.shape or not np.array_equal(labels >= 0, valid):
        raise ValueError("Cluster labels do not match the canonical UV map.")
    if colors.ndim != 2 or colors.shape[1] != 3 or not np.isfinite(colors).all():
        raise ValueError("Cluster colors must be finite RGB values.")
    if np.any(labels[valid] >= len(colors)):
        raise ValueError("Cluster labels refer to missing colors.")

    lat_samples, lon_samples, sample_labels = _spline_samples(clusters, longitude, colatitude, valid)
    if noise_pos or noise_color:
        if (position_std.shape != colors.shape or color_std.shape != colors.shape
                or not np.isfinite(clusters.positions).all()
                or not np.isfinite(position_std).all() or not np.isfinite(color_std).all()
                or np.any(position_std < 0) or np.any(color_std < 0)):
            raise ValueError("Invalid cluster centers or deviations.")
    if noise_color:
        colors = np.clip(colors + rng.uniform(-1, 1, size=colors.shape) * color_std * noise_color, 0, 1)
    positions = clusters.positions
    reference = clusters.reference_positions
    if noise_pos:
        directions = _spherical_directions(clusters.positions)
        moved = directions + rng.uniform(-1, 1, size=directions.shape) * position_std * noise_pos
        lengths = np.linalg.norm(moved, axis=1)
        if np.any(lengths < 1e-12):
            raise ValueError("Perturbed cluster center has no spherical direction.")
        moved /= lengths[:, None]
        moved_lon, moved_lat = cartesian_to_spherical(*moved.T)
        positions = np.column_stack((moved_lat, moved_lon))
        if reference is None:
            reference = clusters.positions
    clusters = clusters._replace(positions=positions, colors=colors, reference_positions=reference)
    rows = np.rint(np.linspace(0, valid.shape[0] - 1, image_size)).astype(int)
    columns = np.rint(np.linspace(0, valid.shape[1] - 1, image_size)).astype(int)
    out_valid = valid[rows[:, None], columns[None, :]]
    out_lat = colatitude[rows[:, None], columns[None, :]][out_valid]
    out_lon = longitude[rows[:, None], columns[None, :]][out_valid]
    result = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    result[out_valid] = np.rint(_spline_colors(
        clusters, lat_samples, lon_samples, sample_labels, out_lat, out_lon
    ) * 255).astype(np.uint8)

    return result


def create_base_coat(input_path: Path, output_path: Path, canonical_path: Path, image_size: int):
    """Write the base-coat image and a textured copy of the canonical mesh."""
    result = create_base_coat_image(input_path, canonical_path, image_size)
    stem = f"{input_path.stem}_base_coat"
    image_path = output_path / f"{stem}.png"
    material_path = output_path / f"{stem}.mtl"
    Image.fromarray(result).save(image_path)
    write_material_file(material_path, shlex.quote(image_path.name))
    vertices, uvs, _, normals, faces, uv_faces, normal_faces, _ = read_obj(canonical_path)
    write_obj(output_path / f"{stem}.obj", vertices, uvs, normals, faces, uv_faces,
              np.asarray(normal_faces), stem, shlex.quote(material_path.name), b_calc_normals=False)


def _resize_float(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if image.shape[1::-1] == size:
        return image.astype(np.float32, copy=False)
    result = np.empty((size[1], size[0], 3), dtype=np.float32)
    for channel in range(3):
        result[..., channel] = np.asarray(
            Image.fromarray(image[..., channel].astype(np.float32)).resize(size, Image.Resampling.LANCZOS)
        )
    return result


def _sphere_map_sized(canonical_path: Path, size: int):
    """Sphere map for a size x size image; resamples the nearest stored map if none exists."""
    if canonical_path.with_name(f"{canonical_path.stem}_{size}_uv_map.npy").exists():
        return _sphere_map(canonical_path, size)
    longitude, colatitude, valid = _sphere_map(canonical_path)
    rows = np.rint(np.linspace(0, valid.shape[0] - 1, size)).astype(float)
    columns = np.rint(np.linspace(0, valid.shape[1] - 1, size)).astype(float)
    grid = np.stack(np.meshgrid(rows, columns, indexing="ij"))
    sine = ndimage.map_coordinates(np.sin(longitude), grid, order=1)
    cosine = ndimage.map_coordinates(np.cos(longitude), grid, order=1)
    return (np.mod(np.arctan2(sine, cosine), 2 * np.pi),
            ndimage.map_coordinates(colatitude, grid, order=1),
            ndimage.map_coordinates(valid.astype(float), grid, order=0) > 0.5)


def _upsample_image(image: np.ndarray, size: tuple[int, int],
                    canonical_path: Path,
                    base_clusters: BaseClusters) -> np.ndarray:
    """Upsample an RGB image (0-255) onto the valid region of a square target size.

    Pixels whose resampling would touch invalid (black) source pixels are
    evaluated from the base-cluster spline using the target's sphere map rather
    than extrapolated. Pixels outside the valid region are black.
    """
    image = light_weight_pad(image, 4)
    result = _resize_float(image, size)
    return result

    if size[0] != size[1] or image.shape[0] != image.shape[1]:
        raise ValueError("Only square images are supported.")
    _, _, old_valid = _sphere_map_sized(canonical_path, image.shape[0])
    longitude, colatitude, valid = _sphere_map_sized(canonical_path, size[0])
    if image.shape[1::-1] == size:
        return np.where(valid[..., None], image, 0).astype(np.float32)
    masked = np.where(old_valid[..., None], image, 0).astype(np.float32)
    result = _resize_float(masked, size)
    weight = _resize_float(np.repeat(old_valid[..., None].astype(np.float32), 3, axis=2), size)[..., 0]
    interior = weight > 0.999
    boundary = valid & ~interior
    if boundary.any():
        full_lon, full_lat, full_valid = _sphere_map(canonical_path)
        lat, lon, labels = _spline_samples(base_clusters, full_lon, full_lat, full_valid)
        result[boundary] = _spline_colors(base_clusters, lat, lon, labels,
                                          colatitude[boundary], longitude[boundary]) * 255.0
    result[~valid] = 0
    return result


def create_detail_image(image: np.ndarray, base_image: np.ndarray) -> np.ndarray:
    """Subtract an inflated image, retaining both positive and negative detail."""
    return np.subtract(image, _resize_float(base_image, image.shape[1::-1]), dtype=np.float32)


def create_detail_pyramid(input_image: np.ndarray, 
                          image_size_lowest_res: int,
                          image_size_highest_res: int,
                          output_path: Path | None = None) -> list[np.ndarray]:
    """Return signed residuals and optionally save their source-image levels."""
    if input_image.ndim != 3 or input_image.shape[2] != 3 or min(input_image.shape[:2]) < image_size_highest_res:
        raise ValueError("Input must be an RGB image at least as large as the final image size.")
    levels = [input_image.astype(np.float32)]
    # Downsample original image, until it's the size of the base coat-to-be
    while levels[-1].shape[:2] != (image_size_lowest_res, image_size_lowest_res):
        height, width = levels[-1].shape[:2]
        size = (max(image_size_lowest_res, (width + 1) // 2),
                max(image_size_lowest_res, (height + 1) // 2))
        if size[0] > image_size_highest_res:
            levels[0] = _resize_float(levels[-1], size)
        else:
            levels.append(_resize_float(levels[-1], size))
            light_weight_pad(levels[-1], 2)
    # High-pass filter the lowest level image to start the detail image process
    img = Image.fromarray(np.rint(np.clip(levels[-1], 0, 255)).astype(np.uint8))
    low_pass = img.filter(ImageFilter.GaussianBlur(radius=5))
    low_pass_img = np.array(low_pass, dtype=np.float32)
    details = [create_detail_image(levels[-1], low_pass_img)]
    details.extend(create_detail_image(levels[index], levels[index + 1])
                   for index in range(len(levels) - 2, -1, -1))
    if output_path is not None:
        for index, image in enumerate(reversed(levels)):
            image_pixels = np.rint(np.clip(image, 0, 255)).astype(np.uint8)
            image_path = output_path.with_name(f"{output_path.name}_pyramid_{index}.png")
            Image.fromarray(image_pixels).save(image_path)
        image_pixels = np.rint(np.clip(low_pass_img, 0, 255)).astype(np.uint8)
        image_path = output_path.with_name(f"{output_path.name}_pyramid_low_pass.png")
        Image.fromarray(image_pixels).save(image_path)
    return details


def create_variation(input_path: Path, output_path: Path, image_size_start: int = 128,
                     image_size_final: int = 2048, noise_pos: float = 0.0,
                     noise_color: float = 0.0, noise_detail: float = 0.0,
                     canonical_path: Path = Path("./DataCanonical/apple_fullres.obj"),
                     b_write_debug_images: bool = False):
    """Reconstruct a texture using perturbed cluster centers and signed details.

    An image_size_final of -1 preserves the original texture dimensions.
    """
    for name, value in (("noise_pos", noise_pos), ("noise_color", noise_color),
                        ("noise_detail", noise_detail)):
        _validate_noise(value, name)
    if isinstance(image_size_start, bool) or not isinstance(image_size_start, int) or image_size_start < 2:
        raise ValueError("image_size_start must be an integer of at least 2.")
    if (isinstance(image_size_final, bool) or not isinstance(image_size_final, int)
            or (image_size_final != -1 and image_size_final < image_size_start)):
        raise ValueError("image_size_final must be -1 or at least image_size_start.")

    with Image.open(input_path) as image:
        image = image.convert("RGB")
        if image_size_final != -1:
            image = image.resize((image_size_final, image_size_final), Image.Resampling.LANCZOS)
        input_image = np.asarray(image)
    if b_write_debug_images:
        debug_image_path = output_path.with_name(f"{output_path.name}_input.png")
        Image.fromarray(input_image).save(debug_image_path)
    if b_write_debug_images:
        debug_image_path = output_path.parent / "TextureBase" / f"{output_path.name}.png"
    else:
        debug_image_path = None
    
    detail_pyramid = create_detail_pyramid(input_image=input_image, 
                                           image_size_lowest_res=image_size_start,
                                           image_size_highest_res=image_size_final,
                                           output_path=debug_image_path)
    rng = np.random.default_rng()
    base_clusters = BaseClusters.read(_cluster_path(input_path))
    if noise_pos or noise_color:
        final_image = create_base_coat_image(input_path, canonical_path, image_size_start,
                                             noise_pos, noise_color, rng).astype(np.float32)
    else:
        base_coat = create_base_coat_image(input_path, canonical_path, image_size_start)
        final_image = base_coat.astype(np.float32)
    for level, detail in enumerate(detail_pyramid):
        scale = max(abs(float(detail.min())), abs(float(detail.max())))
        if scale == 0:
            scale = 1.0
        scale = scale / 2.0
        detail_image = np.rint(np.clip(detail * (127.0 / scale) + 128.0, 0, 255)).astype(np.uint8)
        if b_write_debug_images:
            Image.fromarray(detail_image).save(output_path / f"{input_path.stem}_detail_{level}.png")
        if final_image.shape != detail.shape:
            final_image = _upsample_image(final_image, detail.shape[1::-1], canonical_path=canonical_path, base_clusters=base_clusters)
        if noise_detail:
            detail_std = detail.std(axis=(0, 1))
            for start in range(0, len(detail), 128):
                part = detail[start:start + 128]
                noise = rng.uniform(-1, 1, part.shape).astype(np.float32)
                final_image[start:start + 128] += part + noise * detail_std * noise_detail
        else:
            final_image += detail
    final_image = np.rint(np.clip(final_image, 0, 255)).astype(np.uint8)
    Image.fromarray(final_image).save(output_path, quality=95, subsampling=0)
    return final_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default="/Users/cindygrimm/PycharmProjects/data/ScannedModels/ProsserEnvyApples/", help="Directory the paths are relative to")
    parser.add_argument("--input-path", default=Path("PaddedTexture/Envy_001_FullRes.obj"), type=Path)
    parser.add_argument("--output-path", default=Path("TextureBase/"), type=Path)
    parser.add_argument("--input_canonical", default=Path("./DataCanonical/apple_fullres.obj"), type=Path)
    parser.add_argument("--image-size", default=128, type=int)
    parser.add_argument("--image-size-final", default=-1, type=int,
                        help="Variation size; -1 retains the source texture dimensions.")
    parser.add_argument("--n-colors", default=30, type=int)
    parser.add_argument("--noise-pos", default=0.2, type=float, help="Position noise as a fraction of cluster standard deviation.")
    parser.add_argument("--noise-color", default=0.2, type=float, help="Color noise as a fraction of cluster standard deviation.")
    parser.add_argument("--noise-detail", default=0.3, type=float, help="Detail noise as a fraction of each level's standard deviation.")
    args = parser.parse_args()

    #kmeans_base_coat(input_path=args.root_dir / args.input_path, 
    #                 output_path=args.root_dir / args.output_path, 
    #                 canonical_path=args.input_canonical, 
    #                 n_clusters=args.n_colors,
    #                 image_res=args.image_size)
    create_base_coat(input_path=args.root_dir / args.input_path, 
                     output_path=args.root_dir / args.output_path, 
                     canonical_path=args.input_canonical, 
                     image_size=args.image_size,
                     b_write_debug_images=False)

    create_variation(input_path=args.root_dir / args.input_path, 
                     output_path=args.root_dir / args.output_path, 
                     image_size_start=args.image_size, 
                     image_size_final=args.image_size_final,
                     noise_pos=args.noise_pos,
                     noise_color=args.noise_color,
                     noise_detail=args.noise_detail,
                     canonical_path=args.input_canonical)
if __name__ == "__main__":
    main()
