import unittest

import numpy as np

from remove_calyx_and_patch import (
    _fit_and_relax_patch_uvs, _grid_patch, _largest_inscribed_circle,
    _ordered_calyx_boundary,
)
from uv_texture import texture_map_labels.circle_centers, texture_map_labels.circle_radii


class GridPatchUVTest(unittest.TestCase):
    def test_orders_saved_ring_from_removed_face_edges(self):
        faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        ordered = _ordered_calyx_boundary([0, 2, 1, 3], faces, set(range(4)))
        self.assertEqual(set(ordered), {0, 1, 2, 3})
        edges = {tuple(sorted(face[:2])) for face in faces}
        self.assertEqual({tuple(sorted((ordered[i], ordered[(i + 1) % 4])))
                          for i in range(4)}, edges)

    def test_geometry_grid_is_independent_of_irregular_uv_ring(self):
        count = 80
        angles = np.arange(count) * 2 * np.pi / count
        circle = np.column_stack((np.cos(angles), np.sin(angles)))
        vertices = np.column_stack((4 * circle[:, 0], np.zeros(count), 4 * circle[:, 1]))
        vertices = np.vstack((vertices, [0.7, 0, 0.4]))
        faces = np.array([[i, (i + 1) % count, count] for i in range(count)])
        ring = list(range(count))
        regular = np.vstack((texture_map_labels.circle_centers[1] + 0.5 * texture_map_labels.circle_radii * circle, texture_map_labels.circle_centers[1]))
        radii = 0.85 + 0.22 * np.cos(7 * angles)
        irregular = np.vstack((texture_map_labels.circle_centers[1] + 0.5 * texture_map_labels.circle_radii * radii[:, None] * circle,
                               texture_map_labels.circle_centers[1]))
        regular_points, _, regular_faces, _ = _grid_patch(
            vertices, regular, faces, faces, ring, vertices[count]
        )
        points, patch_uvs, triangles, center = _grid_patch(
            vertices, irregular, faces, faces, ring, vertices[count]
        )
        np.testing.assert_allclose(points, regular_points)
        np.testing.assert_array_equal(triangles, regular_faces)
        np.testing.assert_allclose(patch_uvs[:count], irregular[:count])
        circle_center, circle_radius = _largest_inscribed_circle(vertices[:count, [0, 2]])
        self.assertTrue(np.all(np.linalg.norm(points[count:, [0, 2]] - circle_center, axis=1)
                               < circle_radius))
        np.testing.assert_allclose(points[center, [0, 2]], circle_center)
        grid = (points[count:, [0, 2]] - circle_center) / (2 * circle_radius / (count // 20))
        np.testing.assert_allclose(grid, np.round(grid), atol=1e-10)
        self.assertEqual(len(grid), 9)
        self.assertTrue(np.all(np.linalg.norm(patch_uvs[count:] - texture_map_labels.circle_centers[1], axis=1)
                               <= 0.45 * texture_map_labels.circle_radii))

    def test_patch_uvs_use_face_indices(self):
        count = 40
        angles = np.arange(count) * 2 * np.pi / count
        circle = np.column_stack((np.cos(angles), np.sin(angles)))
        theta = 0.63
        rotation = np.array([[np.cos(theta), -np.sin(theta)],
                             [np.sin(theta), np.cos(theta)]])
        xz = circle @ rotation.T * [4, 3]
        vertices = np.column_stack((xz[:, 0], np.zeros(count), xz[:, 1]))
        vertices = np.vstack((vertices, [0, 0, 0]))
        faces = np.array([[i, (i + 1) % count, count] for i in range(count)])
        ring_uvs = texture_map_labels.circle_centers[1] + 0.5 * texture_map_labels.circle_radii * circle
        uvs = np.vstack((np.zeros((count + 1, 2)), ring_uvs, texture_map_labels.circle_centers[1]))
        uv_faces = faces + count + 1

        for order in (np.arange(count), np.arange(count)[::-1]):
            with self.subTest(clockwise=order[1] < order[0]):
                points, patch_uvs, triangles, center = _grid_patch(
                    vertices, uvs, faces, uv_faces, order, vertices[count]
                )
                np.testing.assert_allclose(patch_uvs[:count], ring_uvs[order])
                self.assertGreater(len(points), count + 1)
                self.assertTrue(np.all(
                    np.linalg.norm(patch_uvs[count:] - texture_map_labels.circle_centers[1], axis=1)
                    <= 0.45 * texture_map_labels.circle_radii
                ))
                self.assertAlmostEqual(points[center, 1], 2)
                coords = points[:, [0, 2]]
                edges = coords[triangles[:, 1:]] - coords[triangles[:, :1]]
                signed_area = (edges[:, 0, 0] * edges[:, 1, 1]
                               - edges[:, 0, 1] * edges[:, 1, 0])
                self.assertTrue(np.all(signed_area * signed_area[0] > 0))
                self.assertGreater(
                    np.linalg.det(points[triangles[0, 1:], :][:, [0, 2]]
                                  - points[triangles[0, 0], [0, 2]]),
                    0,
                )

        mirrored_uvs = uvs.copy()
        mirrored_uvs[count + 1:, 0] = 2 * texture_map_labels.circle_centers[1, 0] - mirrored_uvs[count + 1:, 0]
        _, patch_uvs, triangles, _ = _grid_patch(
            vertices, mirrored_uvs, faces, uv_faces, np.arange(count), vertices[count]
        )
        np.testing.assert_allclose(patch_uvs[:count], mirrored_uvs[count + 1:2 * count + 1])
        self.assertTrue(np.all(
            np.linalg.norm(patch_uvs[count:] - texture_map_labels.circle_centers[1], axis=1)
            <= 0.45 * texture_map_labels.circle_radii
        ))

    def test_similarity_fit_then_two_relaxation_steps(self):
        xz = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1],
                       [-0.3, 0], [0.4, 0]])
        vertices = np.column_stack((xz[:, 0], np.zeros(len(xz)), xz[:, 1]))
        triangles = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 5],
                              [2, 3, 4], [2, 4, 5], [3, 0, 4]])
        theta = 0.6
        rotation = np.array([[np.cos(theta), -np.sin(theta)],
                             [np.sin(theta), np.cos(theta)]])
        fitted = texture_map_labels.circle_centers[1] + (0.45 * texture_map_labels.circle_radii / np.sqrt(2)) * (xz @ rotation)
        initial = fitted.copy()
        initial[4:] = texture_map_labels.circle_centers[1] + (fitted[4:] - texture_map_labels.circle_centers[1]) * 0.5

        expected = fitted.copy()
        for _ in range(2):
            previous = expected.copy()
            for vertex, neighbors in ((4, [0, 2, 3, 5]), (5, [0, 1, 2, 4])):
                weights = 1 / np.linalg.norm(vertices[neighbors] - vertices[vertex], axis=1)
                expected[vertex] = np.average(previous[neighbors], axis=0, weights=weights)
        result = _fit_and_relax_patch_uvs(
            vertices, initial, triangles, 4, np.zeros(2), np.sqrt(2), texture_map_labels.circle_centers[1], 1
        )
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_relaxation_allows_inverted_uv_triangles(self):
        xz = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]], dtype=float)
        vertices = np.column_stack((xz[:, 0], np.zeros(len(xz)), xz[:, 1]))
        triangles = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        ring = np.array([[-1, -1], [1, 1], [1, -1], [-1, 1]], dtype=float)
        uv_points = np.vstack((texture_map_labels.circle_centers[1] + 0.03 * ring, texture_map_labels.circle_centers[1]))
        result = _fit_and_relax_patch_uvs(
            vertices, uv_points, triangles, 4, np.zeros(2), 1, texture_map_labels.circle_centers[1], 1
        )
        edges = result[triangles[:, 1:]] - result[triangles[:, :1]]
        areas = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
        self.assertTrue(np.any(areas < 0))
        self.assertTrue(np.any(areas > 0))
        np.testing.assert_allclose(result[:4], uv_points[:4])
        self.assertLessEqual(np.linalg.norm(result[4] - texture_map_labels.circle_centers[1]), 0.45 * texture_map_labels.circle_radii)

    def test_relaxation_remains_inside_uv_circle(self):
        xz = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]], dtype=float)
        vertices = np.column_stack((xz[:, 0], np.zeros(len(xz)), xz[:, 1]))
        triangles = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        ring = texture_map_labels.circle_centers[1] + [0.2, 0] + 0.01 * xz[:4]
        result = _fit_and_relax_patch_uvs(
            vertices, np.vstack((ring, texture_map_labels.circle_centers[1])), triangles, 4,
            np.zeros(2), 1, texture_map_labels.circle_centers[1], 1
        )
        self.assertGreater(result[4, 0], texture_map_labels.circle_centers[1, 0])
        self.assertLessEqual(np.linalg.norm(result[4] - texture_map_labels.circle_centers[1]), 0.45 * texture_map_labels.circle_radii)

    def test_largest_circle_handles_concave_ring(self):
        boundary = np.array([[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]])
        center, radius = _largest_inscribed_circle(boundary)
        expected = 2 - np.sqrt(2)
        np.testing.assert_allclose(center, [expected, expected], atol=5e-5)
        self.assertAlmostEqual(radius, expected, delta=5e-5)


if __name__ == "__main__":
    unittest.main()
