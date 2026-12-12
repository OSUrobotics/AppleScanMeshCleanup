"""Routines to project sections of the mesh
"""

import argparse
from pathlib import Path

from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm

import numpy as np
from scipy.sparse.linalg import spsolve

from seam_topology import SeamTopology
from obj_geometry import create_adjacency_structure, bfs_graph, compute_edge_locs_line, compute_edge_locs_circle

from scipy.sparse import csc_array
from scipy.sparse.linalg import spsolve

import enum


class TextureMapLabels:
    # An enumerated type that has the bottom, top and middle labels
    class Label(enum.Enum):
        BOTTOM = 0
        TOP = 1
        MIDDLE = 2

    def __init__(self):
        # The variables storing the circle centers, radii, and diamond corners
        self.n_pixels_pad = 3
        self.padding: float = self.n_pixels_pad / 2048.0  # 3 pixels at the highest resolution
        self.diamond_corners = np.array([[0.5, self.padding], 
                                         [1.0 - self.padding, 0.5], 
                                         [0.5, 1.0 - self.padding], 
                                         [self.padding, 0.5]])
        edge_mid_pt = 0.5 * (self.diamond_corners[3, :] + self.diamond_corners[0, :])
        len_to_corner = np.linalg.norm(edge_mid_pt)
        self.circle_radii = 0.375 * len_to_corner - 2.0 * self.padding
        self.calyx_radii = 0.5 * self.circle_radii
        # The length between the corner and the diagonal edge
        cc = 0.4 * len_to_corner
        self.circle_centers = np.array([[1.0 - cc - self.padding, cc + self.padding],
                                        [cc + self.padding, 1.0 - cc - self.padding]])

        self.tex_map_size = 2048

    @staticmethod
    def map_pixel_to_unit_square(img_size: int, u: int, v: int) -> tuple[float, float]:
        """Convert pixel coordinates to unit square coordinates"""
        x = u / (img_size - 1)
        y = v / (img_size - 1)
        return x, y

    @staticmethod
    def map_unit_square_to_pixel(img_size: int, x: float, y: float) -> tuple[int, int]:
        """Convert unit square coordinates to pixel coordinates"""
        u = int(x * (img_size - 1))
        v = int(y * (img_size - 1))
        return u, v

    def get_mask_inside_circle(self, img_size: int, n_pixel_offset: int, which_circle: int) -> np.ndarray:
        """Return a boolean mask indicating which UV coordinates are inside the specified circle
        @img_size: The size of the image (assumed square)
        @n_pixel_offset: The number of pixels to offset the mask boundaries
        @which_circle: 0 for top circle, 1 for bottom circle
        """
        # Check circles
        offset = n_pixel_offset / img_size
        # Create an numpy of the size of the image with x,y coordinates of each pixel
        xv, yv = np.meshgrid(np.linspace(0, 1.0, img_size), np.linspace(0, 1.0, img_size))
        # All pixels within 
        circle_x = xv - texture_map_labels.circle_centers[which_circle, 0]
        circle_y = yv - texture_map_labels.circle_centers[which_circle, 1]
        circle_radius = np.sqrt(circle_x ** 2 + circle_y ** 2)
        inside_circle = circle_radius < texture_map_labels.circle_radii + offset
        return inside_circle, xv, yv

    def get_mask_diamond(self, img_size: int, n_pixel_offset: int) -> np.ndarray:
        offset = n_pixel_offset / img_size

        # Create an numpy of the size of the image with x,y coordinates of each pixel
        xv, yv = np.meshgrid(np.linspace(0, 1.0, img_size), np.linspace(0, 1.0, img_size))
        # Rotate the diamond back and scale and check within 0 to 1
        x_square, y_square = self.map_diamond_to_square(xv, yv)

        inside_diamond = np.abs(x_square - 0.5) < 0.5 + offset
        inside_diamond &= np.abs(y_square - 0.5) < 0.5 + offset
        return inside_diamond, xv, yv

    def get_mask_inside(self, img_size: int, n_pixel_offset: int) -> np.ndarray:
        """Return a boolean mask indicating which UV coordinates are inside the diamond and circle regions
        @img_size: The size of the image (assumed square)
        @n_pixel_offset: The number of pixels to offset the mask boundaries
        """
        """Return a boolean mask indicating which UV coordinates are inside the diamond and circle regions
        @img_size: The size of the image (assumed square)
        @n_pixel_offset: The number of pixels to offset the mask boundaries
        """
        inside_top_circle, xv, yv = self.get_mask_inside_circle(img_size, n_pixel_offset, 0)
        inside_bottom_circle, _, _ = self.get_mask_inside_circle(img_size, n_pixel_offset, 1)
        inside_diamond, _, _ = self.get_mask_diamond(img_size, n_pixel_offset)

        mask = inside_top_circle | inside_bottom_circle | inside_diamond
        return mask, xv, yv
    
    def get_mask_outside(self, img_size: int, n_pixel_offset: int) -> np.ndarray:
        """Return a boolean mask indicating which UV coordinates are inside the diamond and circle regions
        @img_size: The size of the image (assumed square)
        @n_pixel_offset: The number of pixels to offset the mask boundaries
        """
        mask = np.zeros((img_size, img_size), dtype=bool)
        # Check circles
        offset = n_pixel_offset / img_size
        pix_width = 1.0 / img_size
        # get a mask of all pixels inside the circles or the diamond
        mask = np.zeros((img_size, img_size), dtype=bool)
        # Create an numpy of the size of the image with x,y coordinates of each pixel
        xv, yv = np.meshgrid(np.linspace(0, 1.0, img_size), np.linspace(0, 1.0, img_size))
        # All pixels within 
        top_circle_x = xv - texture_map_labels.circle_centers[0, 0]
        top_circle_y = yv - texture_map_labels.circle_centers[0, 1]
        top_circle_radius = np.sqrt(top_circle_x ** 2 + top_circle_y ** 2)
        outside_top_circle = top_circle_radius < texture_map_labels.circle_radii + offset

        bottom_circle_x = xv - texture_map_labels.circle_centers[1, 0]
        bottom_circle_y = yv - texture_map_labels.circle_centers[1, 1]
        bottom_circle_radius = np.sqrt(bottom_circle_x ** 2 + bottom_circle_y ** 2)
        outside_bottom_circle = bottom_circle_radius < texture_map_labels.circle_radii + offset

        # Rotate the diamond back and scale and check within 0 to 1
        x_square, y_square = self.map_diamond_to_square(xv, yv)

        outside_diamond = np.abs(x_square - 0.5) <= 0.5 + offset
        outside_diamond &= np.abs(y_square - 0.5) <= 0.5 + offset
        outside = outside_top_circle | outside_bottom_circle  | outside_diamond
        mask_inside, xv, yv = self.get_mask_inside(img_size=img_size, n_pixel_offset=0)
        mask = outside &~ mask_inside
        return mask, xv, yv
    
    def get_mask_inside_coords(self, img_size: int, n_pixel_offset: int):
        # Get the i, j indices of the pixels that are inside the mask        
        mask_inside, xv, yv = self.get_mask_inside(img_size, n_pixel_offset)
        inside_indices = np.argwhere(mask_inside)
        return inside_indices, xv, yv
    
    def get_mask_outside_coords(self, img_size: int, n_pixel_offset: int):
        # Get the i, j indices of the pixels that are outside the mask
        mask_outside, xv, yv = self.get_mask_outside(img_size, n_pixel_offset)
        outside_indices = np.argwhere(mask_outside)
        return outside_indices, xv, yv

    def map_square_to_diamond(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
        # Map coordinates from the unit square to the diamond shape
        # First move 0.5,0.5 to the origin for rotation
        x_shift_origin = x - 0.5
        y_shift_origin = y - 0.5
        # Rotate by 45 degrees to map the square to the diamond shape
        x_rot = x_shift_origin * np.cos(np.pi / 4) - y_shift_origin * np.sin(np.pi / 4)
        y_rot = x_shift_origin * np.sin(np.pi / 4) + y_shift_origin * np.cos(np.pi / 4)
        # Scale in x and y to bring the diamond corner to corner to be padding
        cur_diag = 0.5 * np.sqrt(2)
        des_diag = 0.5 - self.padding
        scl_amount = des_diag / cur_diag 
        # And shift back to the origin
        x_scl = x_rot * scl_amount
        y_scl = y_rot * scl_amount
        # Sift the center back to 0.5, 0.5
        x_final = x_scl + 0.5
        y_final = y_scl + 0.5
        return x_final, y_final

    def map_diamond_to_square(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
        # Map coordinates from the diamond shape to the unit square
        # First move 0.5, 0.5 to the origin for rotation
        x_shift_origin = x - 0.5
        y_shift_origin = y - 0.5
        # Rotate by -45 degrees to map the diamond to the square shape
        x_rot = x_shift_origin * np.cos(-np.pi / 4) - y_shift_origin * np.sin(-np.pi / 4)
        y_rot = x_shift_origin * np.sin(-np.pi / 4) + y_shift_origin * np.cos(-np.pi / 4)
        # Scale in x and y to bring the diamond corner plus padding to 0
        cur_diag = 0.5 * np.sqrt(2)
        des_diag = 0.5 - self.padding
        scl_amount = cur_diag / des_diag
        # And shift back to the origin
        x_scl = x_rot * scl_amount
        y_scl = y_rot * scl_amount
        # Sift the center back to 0.5, 0.5
        x_final = x_scl + 0.5
        y_final = y_scl + 0.5
        return x_final, y_final

    def map_unit_circle_to_texture(self, x: float | np.ndarray, y: float | np.ndarray,  which_circle: int):
        # Map coordinates from the unit circle to the texture space
        # Example mapping for the first circle
        theta = np.atan2(y, x)
        radii = np.sqrt(x**2 + y**2)
        x = self.circle_centers[which_circle][0] + self.circle_radii[which_circle] * radii * np.cos(theta)
        y = self.circle_centers[which_circle][1] + self.circle_radii[which_circle] * radii * np.sin(theta)
        return x, y


# Create an instance of the texture map labels to use in
texture_map_labels = TextureMapLabels()


def label_vs_and_fs(mesh: mm.Mesh, 
                    seam_topology: SeamTopology)->tuple[list[int], list[int]]:
    """ Label the uv coordinates and the faces with one of three labels: Bottom, Top, and middle """
    # Do a breadth_first search from the top and the bottom caps. The middle is what's left

    # The adjacency structure needs to be complete so that the place circle/diamond will work correctly
    edge_adj = create_adjacency_structure(mesh, no_cross_vs = set())

    # Don't cross these edges in the breadth first search
    no_cross_vs = set(seam_topology.seams["top"].vertex_ids) | set(seam_topology.seams["bottom"].vertex_ids) | set(seam_topology.seams["side"].vertex_ids)
    # Add the top seams vertices in - _place_circle will manually place those the boundary and skip them on the inside loop
    top_vs = set(bfs_graph(edge_adj, start = seam_topology.top_vertex, no_cross_vs = no_cross_vs))
    top_vs = top_vs | set(seam_topology.seams["top"].vertex_ids)

    # Start the bottom cap at the vertex closest to the user-marked bottom point
    if seam_topology.bottom_vertex != -1:
        bottom_vid = seam_topology.bottom_vertex
    else:
        verts = mn.getNumpyVerts(mesh)
        bottom_vid = np.argmin(verts[:, 1])
    bottom_vs = set(bfs_graph(edge_adj, start=bottom_vid, no_cross_vs=no_cross_vs))
    bottom_vs = bottom_vs | set(seam_topology.seams["bottom"].vertex_ids)

    # middle_vs are what's left
    middle_vs = set([indx for indx in range(mesh.topology.numValidVerts()) if indx not in top_vs and indx not in bottom_vs])
    # Add the top, bottom, and side seam vertices to the middle_vs set
    middle_vs = middle_vs | set(seam_topology.seams["side"].vertex_ids)
    middle_vs = middle_vs | set(seam_topology.seams["top"].vertex_ids)
    middle_vs = middle_vs | set(seam_topology.seams["bottom"].vertex_ids)
    check_overlap = (top_vs & bottom_vs) | (top_vs & middle_vs) | (bottom_vs & middle_vs)
    n_side_not_corner = len(seam_topology.seams["side"].vertex_ids) - 2
    if len(check_overlap) + n_side_not_corner != len(no_cross_vs):
        raise ValueError("Regions should only overlap at the seam vertices between top, bottom, and middle regions.")

    top_vs = top_vs | set(seam_topology.seams["top"].vertex_ids)
    bottom_vs = bottom_vs | set(seam_topology.seams["bottom"].vertex_ids)
    # Don't put the seam vs in to middle_vs 
    print(f"Number of vertices: {mesh.topology.numValidVerts()}")
    print(f"Number of seam vs {len(no_cross_vs)}")
    print(f"Number of top vertices: {len(top_vs)}, bottom vertices: {len(bottom_vs)}, middle vertices: {len(middle_vs)}, sum: {len(top_vs) + len(bottom_vs) + len(middle_vs)}")

    return bottom_vs, seam_topology.face_lists["bottom"], top_vs, seam_topology.face_lists["top"], middle_vs, seam_topology.face_lists["middle"], bottom_vid, edge_adj


def place_in_square(mesh: mm.Mesh, 
                     seam_topology: SeamTopology,
                     face_vertex_indices: np.ndarray,
                     edge_adjacency, 
                     inside_vs: list[int], 
                     corners: np.ndarray
                     ):
    """ The corner vertex gets placed at the four  corners. The top and bottom seams go 
    along the upper right and lower left edges of the diamond. The side seam is duplicated and goes along the other two sides
    The vertex_uv locations in texture map space are used to distunguish which copy to use for each vertex star"""
    # The A matrix and b vector for the least squares problem will be set up here. 
    
    # Counts all the boundary vertices once
    top_seam_vs = set(seam_topology.seams["top"].vertex_ids)
    bottom_seam_vs = set(seam_topology.seams["bottom"].vertex_ids)
    side_seam_vs = set(seam_topology.seams["side"].vertex_ids)
    all_boundary = top_seam_vs | bottom_seam_vs | side_seam_vs
    all_inside = set(inside_vs) - all_boundary
    n_side_additional = len(seam_topology.seams["side"].vertex_ids)
    # Side seam is duplicated, corner vertex is placed in four places (one counted in all_boundary)
    n_constraints = len(all_boundary) + len(all_inside) + n_side_additional
    rows = []
    cols = []
    data = []
    #a_mat = np.zeros((n_constraints, n_constraints))
    b_vec = np.zeros((n_constraints, 2))

    map_vid_to_row = {}
    map_row_to_vid = {}
    for vid in inside_vs:
        map_vid_to_row[vid] = []


    # Make a flat list of all the boundary vs, duplicating the side vs and corner vs
    corner_top = (set(seam_topology.seams["side"].vertex_ids) & set(seam_topology.seams["top"].vertex_ids)).pop()
    corner_bottom = (set(seam_topology.seams["side"].vertex_ids) & set(seam_topology.seams["bottom"].vertex_ids)).pop()

    # Double check
    assert corner_top == seam_topology.seams["side"].vertex_ids[0] 
    assert corner_bottom == seam_topology.seams["side"].vertex_ids[-1] 
    assert corner_top == seam_topology.seams["top"].vertex_ids[0]
    assert corner_bottom == seam_topology.seams["bottom"].vertex_ids[0]

    # Top seam is going from corner 0 to corner 1
    #   So corner_top is mapped to corners 0 and 1, corner_bottom is mapped to corners 2 and 3
    count = 0
    for i, corner in enumerate([corner_top, corner_top, corner_bottom, corner_bottom]):
        map_vid_to_row[corner].append(count)
        map_row_to_vid[count] = corner
        rows.append(count)
        cols.append(count)
        data.append(1.0)
        #a_mat[count, count] = 1.0
        b_vec[count, :] = corners[i, :]
        count += 1

    # Now add in the seam boundaries, duplicating the side ones
    # Place the 0 corner at the sart of the top seam and the start of the side seam, 
    #    the 1 corner at the end of top seam and the start of the side seam
    #.   the 2 corner at end of the side seam and the end of the bottom seam
    #.   the 3 corner at the start of the bottom seam and the end of the side seam
    verts = mn.getNumpyVerts(mesh)
    top_vids = seam_topology.seams["top"].vertex_ids    
    top_vids_locs = [v for v in top_vids]
    top_vids_locs.append(top_vids[0])
    top_locs = compute_edge_locs_line(verts, top_vids_locs, corners[0], corners[1])
    side_1_vids = seam_topology.seams["side"].vertex_ids
    side_1_locs = compute_edge_locs_line(verts, side_1_vids, corners[1], corners[2])
    bottom_vids = list(reversed(seam_topology.seams["bottom"].vertex_ids))
    bottom_vids_locs = [v for v in bottom_vids]
    bottom_vids_locs.append(bottom_vids[0])
    bottom_locs = compute_edge_locs_line(verts, bottom_vids_locs, corners[2], corners[3])
    side_2_vids = list(reversed(seam_topology.seams["side"].vertex_ids))
    side_2_locs = compute_edge_locs_line(verts, side_2_vids, corners[3], corners[0])
    # Only pin the middle vertices on the seams - corners are already done. The top and bottom seams start with the corner vertex
    vids = [top_vids[1:], 
            side_1_vids[1:-1],
            bottom_vids[0:-1],
            side_2_vids[1:-1]]
    locs = [top_locs[1:-1], 
            side_1_locs[1:-1], 
            bottom_locs[1:-1], 
            side_2_locs[1:-1]]
    corner_count = 0
    for vids, locs in zip(vids, locs):
        print(f"Corner start {corners[corner_count]}, locs start {locs[0]}")
        print(f"Corner end {corners[(corner_count + 1) % 4]}, locs end {locs[-1]}")
        for indx, vid in enumerate(vids):
            map_vid_to_row[vid].append(count)
            map_row_to_vid[count] = vid
            rows.append(count)
            cols.append(count)
            data.append(1.0)
            #a_mat[count, count] = 1.0
            b_vec[count, :] = locs[indx]
            count += 1
        corner_count += 1
    n_edge_and_corner = count

    for v in inside_vs:
        if v in all_boundary:
            if v == corner_top or v == corner_bottom:
                if len(map_vid_to_row[v]) != 2:
                    raise ValueError(f"Corner vertex {v} does not have exactly 2 mapped vertices.")
            elif v in top_seam_vs or v in bottom_seam_vs:
                if len(map_vid_to_row[v]) != 1:
                    raise ValueError(f"Top or bottom seam vertex {v} does not have exactly 1 mapped vertex.")
            else:
                if not len(map_vid_to_row[v]) == 2:
                    raise ValueError(f"Side seam vertex {v} should have 2 mapped vertices.")
            continue
        elif not len(map_vid_to_row[v]) == 0:
            raise ValueError(f"Inside vertex {v} has a mapped vertex, but shouldn't {map_vid_to_row[v]}.")
        map_vid_to_row[v] = [count]
        map_row_to_vid[count] = v
        count += 1

    if count != n_constraints:
        raise ValueError(f"Count of mapped vertices {count} does not match number of constraints {n_constraints}.") 

    # Get all the vertices of the faces on the right and left side
    vs_on_left_side, vs_on_right_side = _expand_face_side_lists(edge_adjacency=edge_adjacency,
                                                                seam_topology=seam_topology, 
                                                                face_vert_ids=face_vertex_indices)

    for v, v_copies in map_vid_to_row.items():
        if len(v_copies) > 1:
            if v not in side_seam_vs:
                raise ValueError(f"Vertex {v} has multiple copies but is not on the side seam.")
            
    # Now place the inside the vertices as 1/n * their neighbors
    for i, v in enumerate(all_inside):
        row = map_vid_to_row[v][0]
        assert row >= n_edge_and_corner

        rows.append(row)
        cols.append(row)
        data.append(1.0)
        #a_mat[row, row] = 1.0
        neighbors = [n for n, _ in edge_adjacency[v]]
        edge_lengths = [l for _, l in edge_adjacency[v]]
        len_sum = np.sum(edge_lengths)
        edge_lengths = edge_lengths / len_sum
        #n_neighbors = len(neighbors)
        #perc = 1.0 / n_neighbors

        count_left = 0
        count_right = 0
        for neighbor in neighbors:
            if neighbor in vs_on_left_side:
                count_left += 1
            if neighbor in vs_on_right_side:
                count_right += 1

        for neighbor, el in zip(neighbors, edge_lengths):
            map_v = map_vid_to_row.get(neighbor, None)
            if map_v is None:
                raise ValueError(f"Neighbor vertex {neighbor} not found in map_vs.")
            if len(map_v) == 1:
                # Another inside vertex or top/bottom edge, just take its mapped index
                col = map_v[0]
                if neighbor in top_seam_vs or neighbor in bottom_seam_vs:
                    assert col < n_edge_and_corner
                else:
                    assert col >= n_edge_and_corner
            else:
                if neighbor == corner_top:
                    # This one is backwards
                    if count_left > 0 and count_right == 0:
                        col = map_v[1]
                    elif count_right > 0 and count_left == 0:
                        col = map_v[0]
                    else:
                        for nv, _ in edge_adjacency[neighbor]:
                            print(f"Neighbor vertex {nv} of vertex {v}")
                        raise ValueError(f"Neighbor vertex {neighbor} not found on either side of the seam.")
                else:
                    if count_left > 0 and count_right == 0:
                        col = map_v[0]
                    elif count_right > 0 and count_left == 0:
                        col = map_v[1]
                    else:
                        for nv, _ in edge_adjacency[neighbor]:
                            print(f"Neighbor vertex {nv} of vertex {v}")
                        raise ValueError(f"Neighbor vertex {neighbor} not found on either side of the seam.")
                assert col < n_edge_and_corner
            rows.append(row)
            cols.append(col)
            data.append(-el)
            #a_mat[row, col] = -perc

    touch_col = np.zeros(n_constraints, dtype=np.int32)
    touch_row = np.zeros(n_constraints, dtype=np.int32)
    for row, col in zip(rows, cols):
        touch_col[col] += 1
        touch_row[row] += 1
    for indx in range(n_edge_and_corner):
        assert touch_row[indx] == 1
    for indx, nc in enumerate(touch_col):
        if nc == 1:
            print(f"Column with only one touch: {indx}, {nc}")

    # map_vs takes the vertex index to the index in x
    # map_back_vs maps the index in x back to the vertex index
    # They should be mutually consistent. 
    #.  Each x index maps to a single vertex index, but vertices on the sides/corners map to multiple indices in x
    all_row_ids_in_map = set([item for row_ids in map_vid_to_row.values() for item in row_ids])
    all_v_ids_in_map_back = set([item for item in map_row_to_vid.values()])
    for v_id, row_ids in map_vid_to_row.items():
        assert(v_id in all_v_ids_in_map_back)
        for r_id in row_ids:
            assert(r_id in all_row_ids_in_map)
    for row_id, v_id in map_row_to_vid.items():
        assert(v_id in all_v_ids_in_map_back)
        assert(row_id in all_row_ids_in_map)

    a_mat = csc_array((data, (rows, cols)), shape=(n_constraints, n_constraints))
    x = spsolve(a_mat, b_vec)

    all_seam_vs = set(top_seam_vs | bottom_seam_vs | side_seam_vs)
    all_inside_only = inside_vs - all_seam_vs
    return x, map_vid_to_row, map_row_to_vid, vs_on_left_side, vs_on_right_side, all_seam_vs, all_inside_only


def _expand_face_side_lists(edge_adjacency, 
                            seam_topology: SeamTopology, 
                            face_vert_ids: np.ndarray): 
    """ The faces originally labeled left and right are those only actually sharing an edge of the seam.
    This expands the face list (and vertex list) to include all of the faces/vertices adjacent"""
    top_seam_vs = set(seam_topology.seams["top"].vertex_ids)
    bottom_seam_vs = set(seam_topology.seams["bottom"].vertex_ids)
    side_seam_vs = set(seam_topology.seams["side"].vertex_ids)
    all_boundary = top_seam_vs | bottom_seam_vs | side_seam_vs

    vs_on_right_side = set()
    vs_on_left_side = set()
    right_side_faces = set(seam_topology.face_lists["right_side_seam"])
    left_side_faces = set(seam_topology.face_lists["left_side_seam"])
    top_faces = set(seam_topology.face_lists["top"])
    bottom_faces = set(seam_topology.face_lists["bottom"])
    if left_side_faces.intersection(right_side_faces):
        raise ValueError(f"Left and right side faces should not overlap {left_side_faces.intersection(right_side_faces)}.")

    faces_to_label = set()
    for indx, face in enumerate(face_vert_ids): 
        if indx in left_side_faces or indx in right_side_faces:
            continue       
        if indx in top_faces or indx in bottom_faces:
            continue
        count_seam = np.count_nonzero(set(face) & side_seam_vs)
        count_top = np.count_nonzero(set(face) & top_seam_vs)
        count_bottom = np.count_nonzero(set(face) & bottom_seam_vs)
        if count_seam > 0:
            # Face has two vertices along the top or bottom seam, and only one of the face (this is a corner face)
            if count_top == 2 or count_bottom == 2:
                continue
            if count_top > 0 or count_bottom > 0:
                print(f"Corner face detected: {indx} {count_seam}, {count_top}, {count_bottom}")
            faces_to_label.add(indx)

    print(f"Unassigned faces {len(faces_to_label)}")
    for vs, sl in zip((vs_on_left_side, vs_on_right_side), (left_side_faces, right_side_faces)):
        for face in sl:
            for vid in face_vert_ids[face]:
                if vid not in all_boundary:
                    vs.add(int(vid))

        b_expanded = True
        while b_expanded:
            b_expanded = False
            vs_to_add = set()
            for v in vs:
                # Look at the neighbors of the vertices that are in the current set of left/right seam vs
                for neighbor, _ in edge_adjacency[v]:
                    # Skip neighbors on the side seam so we don't cross it
                    if neighbor in side_seam_vs:
                        continue

                    faces_labeled = set()
                    # Look for faces that are in the unlabeled set that have neighbor in them
                    for indx, unlabeled_face in enumerate(faces_to_label):
                        if neighbor in face_vert_ids[unlabeled_face]:
                            sl.add(unlabeled_face)
                            faces_labeled.add(unlabeled_face)
                            if neighbor not in top_seam_vs and neighbor not in bottom_seam_vs:
                                vs_to_add.add(neighbor)
                            b_expanded = True
                    faces_to_label = faces_to_label - faces_labeled

            vs.update(vs_to_add)

        for face in sl:
            for vid in face_vert_ids[face]:
                if vid not in all_boundary:
                    vs.add(int(vid))
        print(f"Unassigned faces {len(faces_to_label)}")

    if left_side_faces.intersection(right_side_faces):
        raise ValueError(f"Left and right side faces should not overlap {vs_on_left_side.intersection(right_side_faces)}.")
    if vs_on_left_side.intersection(vs_on_right_side):
        raise ValueError(f"Left and right side vertices should not overlap {vs_on_left_side.intersection(vs_on_right_side)}.")
    seam_topology.face_lists["left_side_seam"] = left_side_faces
    seam_topology.face_lists["right_side_seam"] = right_side_faces
    return vs_on_left_side, vs_on_right_side


def place_in_circle(mesh: mm.Mesh, edge_adjacency, boundary_vs: list[int], inside_vs: list[int], center: int, radius = 1.0):
    """ Set up a least squares problem to place the inside vertices in a circle defined by the boundary vertices and the center. 
    Use the edge lengths as weights in the least squares problem to maintain the relative distances between vertices. 
    Place the boundary vertices on the circle based on their original edge lengths.
    Place the center vertex at the origin."""

    count = 0
    map_vid_to_row = {center: count}
    map_row_to_vid = {count: center}

    count += 1
    for i, v in enumerate(boundary_vs):
        map_vid_to_row[v] = count
        map_row_to_vid[count] = v
        count += 1

    # Include the center vertex because it is pinned,
    boundary_set = set(boundary_vs) | set([center])
    for i, v in enumerate(inside_vs):
        if v in boundary_set:
            continue
        map_vid_to_row[v] = count
        map_row_to_vid[count] = v
        count += 1

    # The A matrix and b vector for the least squares problem will be set up here. 
    n_constraints = len(inside_vs)

    if count != n_constraints:
        raise ValueError(f"Expected {n_constraints} constraints, but got {count}.")

    rows = []
    cols = []
    data = []
    # a_mat = np.zeros((n_constraints, n_constraints))
    b_vec = np.zeros((n_constraints, 2))

    # For now, we just place the boundary vertices on the circle and the center at the origin.
    # Compute the total perimeter length of the boundary
    verts = mn.getNumpyVerts(mesh)

    # Place the center vertex at the origin
    count_constraints = 0
    rows.append(count_constraints)
    cols.append(count_constraints)
    data.append(1.0)
    b_vec[count_constraints] = np.array([0.0, 0.0])
    count_constraints += 1

    # Place the boundary vertices on the circle based on their original edge lengths
    edge_locs = compute_edge_locs_circle(verts, boundary_vs, radius)
    for i in range(len(boundary_vs)):
        rows.append(count_constraints)
        cols.append(count_constraints)
        data.append(1.0)
        loc = edge_locs[i]
        b_vec[count_constraints] = loc
        count_constraints += 1

    # Now place the inside the vertices as 1/n * their neighbors
    for i, v in enumerate(inside_vs):
        if v in boundary_set or v == center:
            continue
        rows.append(count_constraints)
        cols.append(count_constraints)
        data.append(1.0)
        neighbors = [n for n, _ in edge_adjacency[v]]
        edge_lengths = [l for _, l in edge_adjacency[v]]
        len_sum = np.sum(edge_lengths)
        edge_lengths = edge_lengths / len_sum
        #n_neighbors = len(neighbors)
        #perc = 1.0 / n_neighbors
        for neighbor, el in zip(neighbors, edge_lengths):
            map_v = map_vid_to_row.get(neighbor, None)
            if map_v is None:
                print(f"vertex {v}: Neighbor vertex {neighbor} not found in map_vs.")
                raise ValueError(f"Neighbor vertex {neighbor} not found in map_vs.")
            rows.append(count_constraints)
            cols.append(map_v)
            data.append(-el)
        count_constraints += 1

    a_mat = csc_array((data, (rows, cols)), shape=(n_constraints, n_constraints))
    x = spsolve(a_mat, b_vec)

    # map_vid_to_row takes the vertex index to the index in x
    # map_row_to_vid maps the index in x back to the vertex index
    # They should be mutually consistent. 
    #.  Each x index maps to a single vertex index, but vertices on the sides/corners map to multiple 
    all_row_ids_in_map = set([item for item in map_vid_to_row.values()])
    all_v_ids_in_map_back = set([item for item in map_row_to_vid.values()])
    for v_id, row_id in map_vid_to_row.items():
        assert(v_id in all_v_ids_in_map_back)
        assert(row_id in all_row_ids_in_map)
    for row_id, v_id in map_row_to_vid.items():
        assert(v_id in all_v_ids_in_map_back)
        assert(row_id in all_row_ids_in_map)

    all_inside_only = inside_vs - boundary_set

    return x, map_vid_to_row, map_row_to_vid, boundary_set, all_inside_only


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize an OBJ's UV charts and texture.")
    parser.add_argument("input", nargs="?", default="/Users/cindygrimm/PycharmProjects/data/ScannedModels/ProsserEnvyApples/BlenderRebaked/Envy_002_FullRes.obj", type=Path, help="Rebaked textured OBJ")
    parser.add_argument("output", nargs="?", default="/Users/cindygrimm/PycharmProjects/data/ScannedModels/ProsserEnvyApples/NormalizedTexture/Envy_002_FullRes_seam.obj", type=Path, help="Output OBJ path")
    parser.add_argument("seams", nargs="?", default="/Users/cindygrimm/PycharmProjects/data/ScannedModels/ProsserEnvyApples/Parameterized", type=Path, help="Directory containing seam topology JSON files")
    args = parser.parse_args()

    # Check that the corners are correctly setup
    img_size = 64
    x_square, y_square = np.meshgrid(np.linspace(0, 1.0, img_size), np.linspace(0, 1.0, img_size))

    x_diamond, y_diamond = texture_map_labels.map_square_to_diamond(x_square, y_square)
    corner_indices = [(0, 0), (0, img_size - 1), (img_size - 1, img_size - 1), (img_size - 1, 0)]
    for corner in range(0, 4):
        corner_x = x_diamond[corner_indices[corner]]
        corner_y = y_diamond[corner_indices[corner]]
        print(f"Corner {corner}: ({corner_x}, {corner_y})")
        diamond_corner = texture_map_labels.diamond_corners[corner, :]
        print(f"Expected diamond corner {corner}: ({diamond_corner[0]}, {diamond_corner[1]})")
        assert(np.isclose(corner_x, diamond_corner[0]))
        assert(np.isclose(corner_y, diamond_corner[1], 1e-3))

    x_back, y_back = texture_map_labels.map_diamond_to_square(x_diamond, y_diamond)
    assert(np.allclose(x_back, x_square))
    assert(np.allclose(y_back, y_square))

    from PIL import Image
    inside_mask, xv, yv = texture_map_labels.get_mask_inside(img_size=256, n_pixel_offset=0)
    inside_mask = inside_mask.astype(np.uint8) * 255
    Image.fromarray(inside_mask).save("./DataCanonical/debug_inside_mask.png")

    outside_mask, xv, yv = texture_map_labels.get_mask_outside(img_size=256, n_pixel_offset=5)
    outside_mask = outside_mask.astype(np.uint8) * 255
    Image.fromarray(outside_mask).save("./DataCanonical/debug_outside_mask.png")


if __name__ == "__main__":
    main()