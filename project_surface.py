""" What is in this file:
   SurfaceLocator supports projecting a point in 3D onto a surface, returning the point and the face id plus barycentric coordidinates.
   This also works for pojecting an image point in 2D onto the circle/diamond face_uv coordinates.
   The routine generate_uv_map is used to generate the uv and face id and barycentrice coordinates for images of different sizes and storing them in DataCanonical
   """

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from PIL import Image

from obj_geometry import read_obj
from projection_routines import texture_map_labels


class SurfaceLocator:
    """Project points onto the mesh.
    Returns projected point and face id and barycentric coordinates"""

    def __init__(self, vertex_locs, face_vids):
        self.triangles = vertex_locs[face_vids]
        self.indices = {}
        self.trees = {}
        ids = np.arange(0, len(self.triangles))
        self.indices = ids
        self.tree = cKDTree(self.triangles[ids].mean(axis=1))

    def locate(self, point):
        n_ids = len(self.indices)
        _, candidates = self.tree.query(point, k=min(64, n_ids))
        triangles = self.triangles[candidates]
        a = triangles[:, 1] - triangles[:, 0]
        b = triangles[:, 2] - triangles[:, 0]
        delta = point - triangles[:, 0]
        aa = np.einsum("ij,ij->i", a, a)
        ab = np.einsum("ij,ij->i", a, b)
        bb = np.einsum("ij,ij->i", b, b)
        ad = np.einsum("ij,ij->i", a, delta)
        bd = np.einsum("ij,ij->i", b, delta)
        determinant = aa * bb - ab * ab
        valid = determinant > 1e-20
        s = np.zeros(len(candidates))
        t = np.zeros(len(candidates))
        s[valid] = (ad[valid] * bb[valid] - bd[valid] * ab[valid]) / determinant[valid]
        t[valid] = (bd[valid] * aa[valid] - ad[valid] * ab[valid]) / determinant[valid]
        valid &= (s >= 0) & (t >= 0) & (s + t <= 1)
        weights = np.column_stack((1 - s - t, s, t))
        projected = np.einsum("ij,ijk->ik", weights, triangles)
        distance = np.linalg.norm(projected - point, axis=1)
        distance[~valid] = np.inf
        for first, second in ((0, 1), (1, 2), (2, 0)):
            edge = triangles[:, second] - triangles[:, first]
            length = np.einsum("ij,ij->i", edge, edge)
            fraction = np.zeros(len(candidates))
            nonzero = length > 1e-20
            fraction[nonzero] = np.clip(
                np.einsum("ij,ij->i", point - triangles[:, first], edge)[nonzero] / length[nonzero], 0, 1
            )
            edge_distance = np.linalg.norm(triangles[:, first] + fraction[:, None] * edge - point, axis=1)
            better = edge_distance < distance
            weights[better] = 0
            weights[better, first] = 1 - fraction[better]
            weights[better, second] = fraction[better]
            distance[better] = edge_distance[better]
        closest = int(np.argmin(distance))
        return int(candidates[closest]), weights[closest], projected[closest]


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


def project_all_pixels_to_surface(vertex_locs,
                                  vertex_uvs,
                                  face_vids,
                                  face_uv_vids, 
                                  image_size: int):
    """ For the canonical mesh, pre-compute/save a mapping from each pixel in the
    texture map to a lat/long on the sphere and a face id plus barycoords.
    Used in creating the texture variations"""
    locator = SurfaceLocator(vertex_uvs, face_uv_vids)
    # triangle points in 3D
    triangles = vertex_locs[face_vids]

    inside_coords, xv, yv = texture_map_labels.get_mask_inside_coords(img_size=image_size, n_pixel_offset=2)

    # Save polar coordinates ( Colatitude \(\theta \in [0, \pi]\) and longitude \(\phi \in [0, 2\pi]\) in radians.)
    uv_map = np.zeros((image_size, image_size, 3))
    face_id_map = np.zeros((image_size, image_size), dtype=int) - 1
    face_barycoords_map = np.zeros((image_size, image_size, 3))
    for pix in inside_coords:
        u = pix[0]
        v = pix[1]
        x = xv[pix[0], pix[1]]
        y = yv[pix[0], pix[1]]

        point = np.array([x, y])
        tri_id, weights, projected = locator.locate(point)
        # Reconstruct the 3D point on the sphere
        point_3d = weights @ triangles[tri_id]
        theta, phi = cartesian_to_spherical(*point_3d)
        uv_map[image_size - v - 1, u, 0] = theta
        uv_map[image_size - v - 1, u, 1] = phi
        face_id_map[image_size - v - 1, u] = tri_id
        face_barycoords_map[image_size - v - 1, u, :] = weights
    return uv_map, face_id_map, face_barycoords_map


def generate_uv_map(input_file: Path, image_size: int = 512):
    """ Read in the mesh and generate the UV map in polar coordinates (theta, phi).
    Write out the polar coordinates both using np write and as an image, mapping theta and phi to hue and saturation."""

    mesh_parts = read_obj(input_file)
    vertex_loc, vertex_uv, vert_uv_ids, vertex_normals, face_triangles, face_uv_triangles, face_norm_ids, mtllibs = mesh_parts
    uv_map, face_id_map, face_barycoords_map = project_all_pixels_to_surface(vertex_locs=vertex_loc,
                                                                             vertex_uvs=vertex_uv,
                                                                             face_vids=face_triangles,
                                                                             face_uv_vids=face_uv_triangles,
                                                                             image_size=image_size)
    # Write the image out as a float16 numpy array
    output_path = input_file.parent / (input_file.stem + f"_{image_size}_uv_map")
    np.save(output_path.with_suffix(".npy"), uv_map.astype(np.float16))
    output_path = input_file.parent / (input_file.stem + f"_{image_size}_face_id_map")
    np.save(output_path.with_suffix(".npy"), face_id_map.astype(np.int32))
    output_path = input_file.parent / (input_file.stem + f"_{image_size}_face_barycoords_map")
    np.save(output_path.with_suffix(".npy"), face_barycoords_map.astype(np.float16))    

    # Save as an image mapping theta and phi to hue and saturation using the PIL library
    hsv_image = np.zeros((image_size, image_size, 3))
    hsv_image[..., 0] = uv_map[..., 0] / (2 * np.pi)  # Hue from theta
    hsv_image[..., 1] = uv_map[..., 1] / np.pi        # Saturation from phi
    hsv_image[..., 2] = 1.0                           # Value
    rgb_image = (np.array(Image.fromarray((hsv_image * 255).astype(np.uint8), mode="HSV").convert("RGB")) / 255.0)
    # Write out .png image
    output_path = input_file.parent / (input_file.stem + f"_{image_size}_uv_map")
    Image.fromarray((rgb_image * 255).astype(np.uint8)).save(output_path.with_suffix(".jpg"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", default=Path("./"), type=Path)
    parser.add_argument("--input-path", default=Path("DataCanonical/apple_fullres.obj"), type=Path)
    parser.add_argument("--image-size", default=128, type=int)
    args = parser.parse_args()

    image_size = args.image_size
    while image_size < 4096:
        generate_uv_map(args.root_dir / args.input_path, image_size=image_size)
        image_size *= 2


if __name__ == "__main__":
    main()

