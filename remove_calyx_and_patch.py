"""Split a textured OBJ at its saved calyx ring and grid-patch the remaining apple."""

import argparse
import heapq
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from seam_topology import SeamTopology
from projection_routines import place_in_circle
from obj_geometry import read_obj, read_texture, write_obj, create_adjacency_structure
from filename_fixing import write_material_file
from patch_stem_calyx_ring import _color_mesh_by_vertex_type
from remove_calyx import _remove_and_renumber, _calyx_faces
from uv_texture import _CAP_CENTERS, _CAP_RADIUS


def _cross(a, b, c):
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _largest_inscribed_circle(boundary):
    """Approximate the largest circle inside a simple polygon to 1e-5 of its span."""
    boundary = np.asarray(boundary, dtype=float)
    edges = np.roll(boundary, -1, axis=0) - boundary
    lengths_squared = np.sum(edges * edges, axis=1)
    if np.any(lengths_squared == 0):
        raise ValueError("Calyx ring has coincident vertices.")
    lower, upper = boundary.min(axis=0), boundary.max(axis=0)
    span = float(np.max(upper - lower))
    if span <= 0:
        raise ValueError("Calyx ring has no XZ extent.")

    def signed_distance(point):
        relative = point - boundary
        t = np.clip(np.sum(relative * edges, axis=1) / lengths_squared, 0, 1)
        distance = float(np.min(np.linalg.norm(relative - t[:, None] * edges, axis=1)))
        crosses = (boundary[:, 1] > point[1]) != ((boundary[:, 1] + edges[:, 1]) > point[1])
        indices = np.flatnonzero(crosses)
        crossings = (boundary[indices, 0] + (point[1] - boundary[indices, 1])
                     * edges[indices, 0] / edges[indices, 1])
        return distance if np.count_nonzero(crossings > point[0]) % 2 else -distance

    center = (lower + upper) / 2
    best_distance = signed_distance(center)
    best_center = center
    queue = []

    def add_cell(point, half):
        distance = signed_distance(point)
        bound = distance + half * math.sqrt(2)
        heapq.heappush(queue, (-bound, float(point[0]), float(point[1]), half, distance))

    add_cell(center, span / 2)
    while queue:
        negative_bound, x, z, half, distance = heapq.heappop(queue)
        if distance > best_distance:
            best_center = np.array([x, z])
            best_distance = distance
        if -negative_bound <= best_distance + span * 1e-5:
            continue
        half /= 2
        for dx in (-half, half):
            for dz in (-half, half):
                add_cell(np.array([x + dx, z + dz]), half)
    if best_distance <= 0:
        raise ValueError("Calyx ring has no interior circle.")
    return best_center, best_distance


def _ordered_calyx_boundary(ring, faces, calyx_fids):
    """Order the saved ring by the edges bordering the removed faces."""
    counts = Counter(
        tuple(sorted((int(face[i]), int(face[(i + 1) % 3]))))
        for face in faces[list(calyx_fids)] for i in range(3)
    )
    adjacency = defaultdict(list)
    for (a, b), count in counts.items():
        if count == 1:
            adjacency[a].append(b)
            adjacency[b].append(a)
    if (len(ring) < 3 or len(set(ring)) != len(ring) or set(adjacency) != set(ring)
            or any(len(neighbors) != 2 for neighbors in adjacency.values())):
        raise ValueError("Calyx faces must have one boundary matching the saved ring.")
    ordered = [int(ring[0])]
    previous = None
    while True:
        neighbors = adjacency[ordered[-1]]
        following = neighbors[0] if neighbors[0] != previous else neighbors[1]
        if following == ordered[0]:
            break
        if following in ordered:
            raise ValueError("Calyx boundary is not a single closed ring.")
        previous = ordered[-1]
        ordered.append(following)
    if len(ordered) != len(ring):
        raise ValueError("Calyx boundary is not a single closed ring.")
    return ordered


def _delaunay_patch(points, triangles, sign, tolerance, scale):
    """Improve interior edges while keeping the calyx boundary fixed."""
    triangles = np.asarray(triangles, dtype=int).copy()
    while True:
        edges = {}
        for index, face in enumerate(triangles):
            for a, b in zip(face, np.roll(face, -1)):
                edges.setdefault(tuple(sorted((int(a), int(b)))), []).append(index)
        changed = False
        for incident in edges.values():
            if len(incident) != 2:
                continue
            first, second = incident
            face = triangles[first]
            other = triangles[second]
            shared = set(face) & set(other)
            for i in range(3):
                a, b, c = map(int, (face[i], face[(i + 1) % 3], face[(i + 2) % 3]))
                if a in shared and b in shared:
                    break
            d = next(int(v) for v in other if v not in shared)
            replacement = np.array([[c, a, d], [c, d, b]])
            if any(sign * _cross(*points[tri]) <= tolerance for tri in replacement):
                continue
            pa, pb, pc = points[[a, b, c]] - points[d]
            determinant = (np.dot(pa, pa) * (pb[0] * pc[1] - pb[1] * pc[0])
                           - np.dot(pb, pb) * (pa[0] * pc[1] - pa[1] * pc[0])
                           + np.dot(pc, pc) * (pa[0] * pb[1] - pa[1] * pb[0]))
            if sign * determinant <= scale ** 4 * 1e-12:
                continue
            triangles[first], triangles[second] = replacement
            changed = True
            break
        if not changed:
            return triangles


def _fit_and_relax_patch_uvs(vertices, uv_points, triangles, ring_count, center_xz,
                             circle_radius, center_uv, uv_sign):
    """Fit a similarity to the ring, then relax the interior with the ring fixed."""
    relative_xz = vertices[:, [0, 2]] - center_xz
    ring_uv = uv_points[:ring_count] - center_uv
    u, _, vt = np.linalg.svd(relative_xz[:ring_count].T @ ring_uv)
    desired_orientation = np.sign(
        sum(_cross(center_xz, vertices[i, [0, 2]], vertices[(i + 1) % ring_count, [0, 2]])
            for i in range(ring_count))
    ) * uv_sign
    orientation = np.linalg.det(u @ vt)
    rotation = u @ np.diag([1, desired_orientation * orientation]) @ vt
    rotated = relative_xz @ rotation
    fit_scale = 0.45 * _CAP_RADIUS / circle_radius

    def valid(candidate):
        return np.all(np.linalg.norm(candidate[ring_count:] - center_uv, axis=1)
                      <= 0.45 * _CAP_RADIUS)

    def move_toward(target):
        step = 1.0
        while step >= 2 ** -40:
            candidate = uv_points.copy()
            candidate[ring_count:] += step * (target - uv_points[ring_count:])
            if valid(candidate):
                return candidate
            step *= 0.5
        raise ValueError("Cannot relax the calyx grid inside its UV circle.")

    uv_points = uv_points.copy()
    uv_points[ring_count:] = center_uv + fit_scale * rotated[ring_count:]
    if not valid(uv_points):
        raise ValueError("Calyx grid must fit inside its UV circle.")
    adjacency = [set() for _ in vertices]
    for a, b, c in triangles:
        for v, w in ((a, b), (b, c), (c, a)):
            adjacency[v].add(w)
            adjacency[w].add(v)
    for _ in range(4):
        target = []
        for vertex in range(ring_count, len(vertices)):
            neighbors = sorted(adjacency[vertex])
            lengths = np.linalg.norm(vertices[neighbors] - vertices[vertex], axis=1)
            if not len(neighbors) or np.any(lengths <= 0):
                raise ValueError("Calyx patch has isolated or coincident vertices.")
            weights = 1 / lengths
            target.append(np.average(uv_points[neighbors], axis=0, weights=weights))
        target = np.asarray(target)
        uv_points = move_toward(target)
    return uv_points


def _grid_patch(vertex_locs, vertex_uvs, face_vertex_ids, face_vertex_uv_ids, calyx_boundary, center_loc):
    """Build the geometry patch with its new UV vertices inside the existing UV ring."""
    vertex_locs = np.asarray(vertex_locs, dtype=float)
    boundary = []
    for v in calyx_boundary:
        boundary.append([vertex_locs[v][0], vertex_locs[v][2]])
    boundary = np.array(boundary)   
    scale = float(np.max(np.ptp(boundary, axis=0)))
    if scale <= 0:
        raise ValueError("Calyx ring has no XZ extent.")
    tolerance = scale * scale * 1e-10
    area = sum(_cross(np.zeros(2), boundary[i], boundary[(i + 1) % len(calyx_boundary)])
               for i in range(len(calyx_boundary)))
    if abs(area) <= tolerance:
        raise ValueError("Calyx ring has zero projected area.")
    sign = 1 if area > 0 else -1
    center_loc = np.asarray(center_loc, dtype=float)
    if center_loc.shape != (3,) or not np.isfinite(center_loc).all():
        raise ValueError("Calyx ring must have a finite 3D center.")

    calyx_face_indices = []
    vertex_uv_map = {}
    for i, face in enumerate(face_vertex_ids):
        for v, uv in zip(face, face_vertex_uv_ids[i]):
            vertex_uv_map[v] = vertex_uvs[uv]
    calyx_face_indices = np.asarray(calyx_face_indices, dtype=int)

    ring_uvs = np.array([vertex_uv_map[v] for v in calyx_boundary])
    center_uv = _CAP_CENTERS[1]
    uv_area = sum(_cross(np.zeros(2), ring_uvs[i], ring_uvs[(i + 1) % len(calyx_boundary)])
                  for i in range(len(calyx_boundary)))
    if abs(uv_area) <= 1e-14:
        raise ValueError("The calyx ring has zero UV area.")
    uv_sign = 1 if uv_area > 0 else -1
    center_xz, circle_radius = _largest_inscribed_circle(boundary)

    points = list(boundary)
    remaining = list(range(len(calyx_boundary)))
    triangles = []
    while len(remaining) > 3:
        for i, current in enumerate(remaining):
            a, b, c = remaining[i - 1], current, remaining[(i + 1) % len(remaining)]
            if sign * _cross(points[a], points[b], points[c]) <= tolerance:
                continue
            if any(
                min(sign * _cross(points[a], points[b], points[p]),
                    sign * _cross(points[b], points[c], points[p]),
                    sign * _cross(points[c], points[a], points[p])) >= -tolerance
                for p in remaining if p not in (a, b, c)
            ):
                continue
            triangles.append((a, b, c))
            remaining.pop(i)
            break
        else:
            raise ValueError("Calyx ring is self-intersecting or cannot be triangulated in XZ.")
    triangles.append(tuple(remaining))

    grid_size = max(3, len(calyx_boundary) // 10)
    spacing = 2 * circle_radius / grid_size

    def insert(point_xz, required=False):
        matches = []
        for index, (a, b, c) in enumerate(triangles):
            triangle = (a, b, c)
            geom_crosses = np.array([
                sign * _cross(points[a], points[b], point_xz),
                sign * _cross(points[b], points[c], point_xz),
                sign * _cross(points[c], points[a], point_xz),
            ])
            if np.min(geom_crosses) >= -tolerance:
                matches.append((index, triangle, geom_crosses))

        if (not matches or any(
                np.linalg.norm(point_xz - points[v]) <= scale * 1e-9
                for _, triangle, _ in matches for v in triangle
        )):
            if required:
                raise ValueError("Calyx center must be inside the projected ring.")
            return None
        new_index = len(points)
        replacement = []
        for _, triangle, geom_crosses in matches:
            for edge in range(3):
                if geom_crosses[edge] > tolerance:
                    replacement.append((triangle[edge], triangle[(edge + 1) % 3], new_index))
        if not replacement:
            if required:
                raise ValueError("Calyx center lies on the boundary of the projected ring.")
            return None
        for index, *_ in reversed(matches):
            triangles.pop(index)
        points.append(point_xz)
        triangles.extend(replacement)
        return new_index

    edge_vectors = np.roll(boundary, -1, axis=0) - boundary
    edge_lengths = np.sum(edge_vectors * edge_vectors, axis=1)
    if np.any(edge_lengths <= tolerance):
        raise ValueError("Calyx ring has coincident vertices.")
    grid_extent = math.ceil(grid_size / 2)
    center_vid = None
    for x in range(-grid_extent, grid_extent + 1):
        for z in range(-grid_extent, grid_extent + 1):
            point = center_xz + spacing * np.array([x, z])
            if np.linalg.norm(point - center_xz) < circle_radius * (1 - 1e-8):
                if x == 0 and z == 0:
                    center_vid = len(points)
                insert(point)
    points = np.asarray(points)
    triangles = _delaunay_patch(points, triangles, sign, tolerance, scale)

    # Interpolate height over the geometry patch.
    fixed_y = np.concatenate((vertex_locs[calyx_boundary, 1], [float(np.mean(vertex_locs[calyx_boundary, 1]))]))
    adjacency = [set() for _ in points]
    for a, b, c in triangles:
        for v, w in ((a, b), (b, c), (c, a)):
            adjacency[v].add(w)
            adjacency[w].add(v)
    n_fixed = len(fixed_y)
    rows, cols, data = [], [], []
    rhs = np.zeros(len(points) - n_fixed)
    for vertex in range(n_fixed, len(points)):
        row = vertex - n_fixed
        rows.append(row)
        cols.append(row)
        data.append(len(adjacency[vertex]))
        for neighbor in adjacency[vertex]:
            if neighbor < n_fixed:
                rhs[row] += fixed_y[neighbor]
            else:
                rows.append(row)
                cols.append(neighbor - n_fixed)
                data.append(-1)
    if len(rhs):
        heights = np.concatenate((fixed_y, spsolve(coo_matrix((data, (rows, cols)),
                                                               shape=(len(rhs), len(rhs))).tocsr(), rhs)))
    else:
        heights = fixed_y
    patch_vertices = np.column_stack((points[:, 0], heights, points[:, 1]))
    # Intersect each center-to-grid ray with the ring so the offset vanishes at its boundary.
    for index in range(len(calyx_boundary), len(points)):
        direction = points[index] - center_xz
        if index == len(calyx_boundary):
            patch_vertices[index, 1] += 2
            continue
        relative = boundary - center_xz
        denominator = direction[0] * edge_vectors[:, 1] - direction[1] * edge_vectors[:, 0]
        valid = np.abs(denominator) > scale * scale * 1e-12
        distances = np.full(len(boundary), np.inf)
        segment_positions = np.full(len(boundary), np.inf)
        distances[valid] = (relative[valid, 0] * edge_vectors[valid, 1]
                            - relative[valid, 1] * edge_vectors[valid, 0]) / denominator[valid]
        segment_positions[valid] = (relative[valid, 0] * direction[1]
                                    - relative[valid, 1] * direction[0]) / denominator[valid]
        hits = distances[(distances >= 1 - 1e-9) & (segment_positions >= -1e-9)
                         & (segment_positions <= 1 + 1e-9)]
        if not len(hits):
            #  The center vertex
            patch_vertices[index, 1] += 2.0
        else:
            radius_ratio = min(1.0, 1.0 / float(np.min(hits)))
            patch_vertices[index, 1] += 2 * (1 - radius_ratio * radius_ratio)
    triangles = np.asarray(triangles, dtype=int)
    uv_points = np.vstack((ring_uvs, np.zeros((len(points) - len(calyx_boundary), 2))))
    #uv_points = _fit_and_relax_patch_uvs(
    #    patch_vertices, uv_points, triangles, len(calyx_boundary), center_xz,
    #    circle_radius, center_uv, uv_sign
    #)
    if sign < 0:
        triangles = triangles[:, [0, 2, 1]]

    for indx in range(0, len(ring_uvs)):
        print(f"Calyx boundary vertex {ring_uvs[indx]}: {uv_points[indx]}")
    return patch_vertices, uv_points, triangles, center_vid


def remove_calyx_and_save(input_path, output_path, seam_path):
    vertex_loc, vertex_uv, vert_uv_ids, vertex_normals, face_triangles, face_uv_triangles, face_norm_triangles, mtllibs = read_obj(input_path)
    seam_file = seam_path / (input_path.stem + "_seam_topology.json")
    with seam_file.open(encoding="utf-8") as stream:
        topology = SeamTopology.from_dict(json.load(stream))

    if "calyx" not in topology.seams or "stem" not in topology.seams:
        raise ValueError("Seam topology must contain a calyx ring and a stem ring.")

    if "calyx" not in topology.seams or "stem" not in topology.seams:
        raise ValueError("Seam topology must contain a calyx ring and a stem ring.")

    vertex_loc, vertex_uv, vert_uv_ids, vertex_normals, face_triangles, face_uv_triangles, face_norm_triangles, mtllibs = read_obj(input_path)
    mesh = mn.meshFromFacesVerts(
        face_triangles.astype(np.int32), vertex_loc.astype(np.float32), duplicateNonManifoldVertices=False
    )

    ring, calyx_faces, calyx_vs = _calyx_faces(mesh=mesh, 
                                                topology=topology,
                                                face_triangles=face_triangles)
    topology.seams["calyx"].vertex_ids = _ordered_calyx_boundary(ring, face_triangles, calyx_faces)
    seam_vertex_ids = {name: list(seam.vertex_ids) for name, seam in topology.seams.items()}

    mesh_back = _remove_and_renumber(topology=topology,
                                     vertex_loc=vertex_loc,
                                     vertex_uv=vertex_uv,
                                     vertex_normals=vertex_normals,
                                     face_triangles=face_triangles,
                                     face_uv_triangles=face_uv_triangles,
                                     face_norm_triangles=face_norm_triangles,
                                     kill_faces=calyx_faces,
                                     kill_vs=calyx_vs
                                     )
    new_vertex_loc, new_vertex_uv, new_vertex_norm, new_face_triangles, new_face_uv_triangles, new_face_normals = mesh_back

    ring = topology.seams["calyx"].vertex_ids
    patch_result = _grid_patch(vertex_locs=new_vertex_loc,
                            vertex_uvs=new_vertex_uv,
                            face_vertex_ids=new_face_triangles,
                            face_vertex_uv_ids=new_face_uv_triangles,
                            calyx_boundary=ring,
                            center_loc=topology.seams["calyx"].center
                        )
    patch_vertices, patch_uvs, patch_faces, center_vid = patch_result

    n_ring = len(ring)
    map_v = {}
    map_uv = {}
    calyx_ring_vs = set(ring)
    # Search through the faces for the ring vertices and copy in the corresponding UV indices
    for f_indx, f_vid in enumerate(new_face_triangles):
        for v_indx, v_id in enumerate(f_vid):
            if v_id in calyx_ring_vs:
                uv_index = new_face_uv_triangles[f_indx][v_indx]
                uv_pt = new_vertex_uv[uv_index]
                map_uv[v_id] = uv_index
    for vid in ring:
        if vid not in map_uv:
            print(f"UV mapping for vertex {vid} not found.")
    for indx in range(0, n_ring):
        map_v[indx] = ring[indx]

    indx_offset_vid = len(new_vertex_loc) - len(ring)
    indx_offset_uv = len(new_vertex_uv) - len(ring)
    for loc in patch_vertices[n_ring:]:
        new_vertex_loc.append(loc)
    for uv in patch_uvs[n_ring:]:
        new_vertex_uv.append(uv)

    for face in patch_faces:
        new_face = []
        for vertex in face:
            if vertex in map_v:
                new_face.append(map_v[vertex])
            else:
                new_face.append(indx_offset_vid + int(vertex))
        new_face_triangles.append(new_face)
        new_face_uv = []
        for vertex in face:
            if vertex < len(ring):
                uv_indx = map_uv[ring[vertex]]
                print(f"{patch_uvs[vertex]}: {new_vertex_uv[uv_indx]}")
                new_face_uv.append(uv_indx)
            else:
                new_face_uv.append(indx_offset_uv + int(vertex))
        new_face_uv_triangles.append(new_face_uv)

    topology.bottom_vertex = indx_offset_vid + center_vid


    new_face_triangles_np = np.array(new_face_triangles, dtype=np.int32)
    new_vertex_loc_np = np.array(new_vertex_loc, dtype=np.float32)
    new_mesh = mn.meshFromFacesVerts(
        new_face_triangles_np, new_vertex_loc_np, duplicateNonManifoldVertices=False
    )
    edge_adj = create_adjacency_structure(mesh=new_mesh)    

    new_vert_ids = [indx for indx in range(indx_offset_vid, len(new_vertex_loc))]
    x, map_vs, map_back_vs = place_in_circle(mesh=new_mesh, 
                                             boundary_vs = topology.seams["calyx"].vertex_ids,
                                             inside_vs=new_vert_ids,
                                             center=_CAP_CENTERS[1],
                                             radius=0.5*_CAP_RADIUS)
    offset_x = len(ring)
    for indx, vid in enumerate(new_vert_ids):
        new_vertex_uv[vid, :] = x[indx + offset_x, :]


    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_texture = read_texture(input_path.parent / mtllibs)
    output_texture = output_path.parent / input_texture.name
    if input_texture.resolve() != output_texture.resolve():
        shutil.copy2(input_texture, output_texture)
    output_material = output_path.with_suffix(".mtl")
    write_material_file(output_material, output_texture.name)
    new_face_tris = np.array(new_face_triangles)
    new_vert_locs = np.array(new_vertex_loc)
    mesh = mn.meshFromFacesVerts(
        new_face_tris.astype(np.int32), new_vert_locs.astype(np.float32), duplicateNonManifoldVertices=False
    )

    new_vertex_norm = []
    for indx in range(len(new_vertex_loc)):
        norm = mesh.normal(mm.VertId(indx))
        new_vertex_norm.append([norm.x, norm.y, norm.z])
    write_obj(
        output_path, new_vertex_loc, new_vertex_uv, new_vertex_norm, new_face_triangles,
        new_face_uv_triangles, new_face_triangles, output_path.stem, output_material.name
    )
    colors = [(0, 0, 255, 255), (0, 255, 0, 255), (255, 0, 0, 255),
              (255, 0, 255, 255), (0, 0, 0, 255)]
    seam_colors = [
        ([new for old, new in zip(seam_vertex_ids[name], seam.vertex_ids) if old not in calyx_vs],
         mm.Color(*colors[index]))
        for index, (name, seam) in enumerate(topology.seams.items())
    ]
    output_mesh = mn.meshFromFacesVerts(
        np.asarray(new_face_triangles, dtype=np.int32),
        np.asarray(new_vertex_loc, dtype=np.float32), duplicateNonManifoldVertices=False
    )
    _color_mesh_by_vertex_type(output_mesh, seam_colors, output_path.with_name(output_path.stem + "_check.ply"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default="/Users/cindygrimm/PycharmProjects/data/ScannedModels/ProsserEnvyApples/", help="Directory the paths are relative to")
    parser.add_argument("input", nargs="?", default="BlenderRebaked/Envy_001_FullRes.obj", type=Path, help="Rebaked textured OBJ")
    parser.add_argument("output", nargs="?", default="CalyxRemoved/Envy_001_FullRes.obj", type=Path, help="Output OBJ path")

    args = parser.parse_args()
    input_path = args.root_dir / args.input if args.root_dir is not None else args.input
    output_path = args.root_dir / args.output if args.root_dir is not None else args.output
    seam_path = args.root_dir / "NormalizedTexture" if args.root_dir is not None else Path("NormalizedTexture")

    remove_calyx_and_save(input_path, output_path, seam_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
