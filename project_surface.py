""" What is in this file:
   SurfaceLocator supports projecting a point in 3D onto a surface, returning the point and the face id plus barycentric coordidinates.
   This also works for pojecting an image point in 2D onto the circle/diamond face_uv coordinates.
   The routine generate_uv_map is used to generate the uv and face id and barycentrice coordinates for images of different sizes and storing them in DataCanonical
   """

import argparse
import collections
import csv
import json
import math
import warnings
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from base_color import cartesian_to_spherical
from filename_fixing import _apple_name_base
from obj_geometry import create_adjacency_structure, read_obj, read_texture
from seam_topology import SeamTopology
from PIL import Image
from uv_texture import texture_map_labels.padding, _CAP_CENTERS, texture_map_labels.circle_radii


class SurfaceLocator:
    """Project points to nearby triangles on the corresponding fitted chart."""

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


def project_all_pixels_to_surface(vertex_locs,
                                  vertex_uvs,
                                  face_vids,
                                  face_uv_vids, 
                                  image_size: int):
    locator = SurfaceLocator(vertex_uvs, face_uv_vids)
    # triangle points in 3D
    triangles = vertex_locs[face_vids]

    pts_to_try = ([np.array([0.5, 0.0]), 
                   np.array([1.0, 0.5]), 
                   np.array([0.995, 0.1]), 
                   np.array([0.801, 0.1]), 
                   np.array([0.745, 0.25])])
    for pt in pts_to_try:
        tri_id, weights, projected = locator.locate(pt)
        point_corner = weights @ triangles[tri_id]
        print(f"Point corner for {pt}: {point_corner} weights {weights}")

    # Skip pixels that are not in the circles at the top or bottom or in the diamond in the middle
    def in_valid_region(u, v):
        for circ_center in _CAP_CENTERS:
            if (u - circ_center[0]) ** 2 + (v - circ_center[1]) ** 2 <= 1.05 * texture_map_labels.circle_radii ** 2:
                return 1
        
        # Middle diamond
        if abs(u - 0.5) + abs(v - 0.5) <= 0.51:
            return 2
        return 0

    # Save polar coordinates ( Colatitude \(\theta \in [0, \pi]\) and longitude \(\phi \in [0, 2\pi]\) in radians.)
    uv_map = np.zeros((image_size, image_size, 3))
    face_id_map = np.zeros((image_size, image_size), dtype=int)
    face_barycoords_map = np.zeros((image_size, image_size, 3))
    for i in range(image_size):
        for j in range(image_size):
            u = i / (image_size - 1)
            v = j / (image_size - 1)
            region = in_valid_region(u, v)
            uv_map[image_size - j - 1, i, 0] = 0
            if region == 0:
                continue
            point = np.array([u, v])
            tri_id, weights, projected = locator.locate(point)
            # Reconstruct the 3D point on the sphere
            point_3d = weights @ triangles[tri_id]
            theta, phi = cartesian_to_spherical(*point_3d)
            uv_map[image_size - j - 1, i, 0] = theta
            uv_map[image_size - j - 1, i, 1] = phi
            face_id_map[image_size - j - 1, i] = tri_id
            face_barycoords_map[image_size - j - 1, i, :] = weights
    return uv_map, face_id_map, face_barycoords_map


def generate_uv_map(input_file: Path, image_size: int = 512):
    """ Read in the mesh and generate the UV map in polar coordinates (theta, phi).
    Write out the polar coordinates both using np write and as an image, mapping theta and phi to hue and saturation."""

    mesh_parts = read_obj(input_file)
    vertex_loc, vertex_uv, vert_uv_ids, vertex_normals, face_triangles, face_uv_triangles, face_norm_ids, mtllibs = mesh_parts
    uv_map, face_id_map, face_barycoords_map = project_all_pixels_to_surface(vertex_loc,
                                           vertex_uv,
                                           face_triangles,
                                           face_uv_triangles,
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
    # Flip in x
    #rgb_image = np.flip(rgb_image, axis=1)
    Image.fromarray((rgb_image * 255).astype(np.uint8)).save(output_path.with_suffix(".png"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", default=Path("./"), type=Path)
    parser.add_argument("--input-path", default=Path("DataCanonical/apple_fullres.obj"), type=Path)
    parser.add_argument("--image-size", default=128, type=int)
    args = parser.parse_args()

    image_size = args.image_size
    while image_size <= 4096:
        generate_uv_map(args.root_dir / args.input_path, image_size=image_size)
        image_size *= 2


if __name__ == "__main__":
    main()

