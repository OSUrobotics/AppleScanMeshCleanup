import argparse
import collections
import csv
import json
import math
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from filename_fixing import _apple_name_base
from obj_geometry import create_adjacency_structure, read_obj, read_texture
from seam_topology import SeamTopology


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
