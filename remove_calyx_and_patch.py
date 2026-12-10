"""Split a textured OBJ at its saved calyx ring and grid-patch the remaining apple."""

import argparse
import heapq
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from scipy.spatial import Delaunay

from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from seam_topology import SeamTopology
from projection_routines import place_in_circle
from obj_geometry import read_obj, read_texture, write_obj, create_adjacency_structure, bfs_graph
from filename_fixing import write_material_file
from patch_stem_calyx_ring import _color_mesh_by_vertex_type
from remove_calyx import _remove_and_renumber, _calyx_faces
from uv_texture import texture_map_labels.circle_centers, texture_map_labels.circle_radii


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


def _place_calyx_vertices_uv(topology: SeamTopology, 
                             mesh,
                             edge_adj,
                             new_vertex_uv,
                             new_vertex_uv_id: list[int]):
    # BFS from the center vertex
    bottom_ring_set = set(topology.seams["bottom"].vertex_ids)
    inside_vs = bfs_graph(adjacency=edge_adj, start=topology.bottom_vertex, no_cross_vs=bottom_ring_set)
    inside_vs = sorted(inside_vs)
    inside_and_bdry_vs = set(inside_vs) | bottom_ring_set
    boundary_vs_rev = topology.seams["calyx"].vertex_ids
    boundary_vs_rev = boundary_vs_rev.reverse()
    res_circle = place_in_circle(mesh=mesh, 
                                edge_adjacency=edge_adj,
                                boundary_vs = topology.seams["bottom"].vertex_ids,
                                inside_vs=inside_and_bdry_vs,
                                center=topology.bottom_vertex,
                                radius=texture_map_labels.circle_radii - 0.01)
    x, map_vs = res_circle[0], res_circle[1]
    x[:, :] = x + texture_map_labels.circle_centers[1]

    # For the calyx ring vertices, just find the corresponding vertex texture id and put it there
    for vid in inside_vs:
        if vid in bottom_ring_set:
            continue
        uv_id = new_vertex_uv_id[vid][0]
        new_vertex_uv[uv_id] = x[map_vs[vid]]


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


def _delaunay_patch(points_xz, boundary_vs: list[int], boundary_uv_vs: list[int], v_offset: int, v_uv_offset: int):
    """Use delauny triangulation to place the triangles"""
    tris = Delaunay(points_xz)
    new_faces = []
    new_uv_faces = []
    # Keep only the faces that are clockwise with the boundary
    # First find the overall direction of the boundary
    n_bdry = len(boundary_vs)
    for simplex in tris.simplices:
        new_face_ids = []
        new_face_uv_ids = []
        for s_id in simplex:
            if s_id < n_bdry:
                new_face_ids.append(boundary_vs[s_id])
                new_face_uv_ids.append(boundary_uv_vs[s_id])
            else:
                new_face_ids.append(s_id + v_offset - n_bdry)
                new_face_uv_ids.append(s_id + v_uv_offset - n_bdry)
            
        new_faces.append(new_face_ids)
        new_uv_faces.append(new_face_uv_ids)
    return new_faces, new_uv_faces

def _smooth_boundary(edge_adj, vertex_locs, boundary_vs: list[int], iterations: int = 1):
    """Smooth the boundary vertices by averaging with their neighbors."""
    expand_vs = set(boundary_vs)
    for _ in range(0, 3):
        current_vs = expand_vs.copy()
        for v in current_vs:
            for n, _ in edge_adj[v]:
                expand_vs.add(n)

    print(f"{vertex_locs[boundary_vs[0]]}")
    for _ in range(iterations):
        new_locs = vertex_locs.copy()
        for v in expand_vs:
            neighbors = [n for n, _ in edge_adj[v]]
            avg_loc = np.mean([vertex_locs[n] for n in neighbors], axis=0)
            new_locs[v] = avg_loc
        vertex_locs = new_locs
    print(f"{vertex_locs[boundary_vs[0]]}")
    return vertex_locs

def _grid_patch(topology: SeamTopology, vertex_locs, vertex_uvs, vertex_uv_ids, face_vertex_ids, face_vertex_uv_ids, calyx_boundary, calyx_uv_boundary, center_loc):
    """Build the geometry patch with its new UV vertices inside the existing UV ring."""
    boundary_locs_xz = []
    boundary_locs_y = []
    for v in calyx_boundary:
        boundary_locs_xz.append([vertex_locs[v][0], vertex_locs[v][2]])
        boundary_locs_y.append(vertex_locs[v][1])
    boundary_locs_xz_np = np.array(boundary_locs_xz)   
    scale = float(np.max(np.ptp(boundary_locs_xz_np, axis=0)))
    if scale <= 0:
        raise ValueError("Calyx ring has no XZ extent.")
    tolerance = scale * scale * 1e-10
    area = sum(_cross(np.zeros(2), boundary_locs_xz_np[i], boundary_locs_xz_np[(i + 1) % len(calyx_boundary)])
               for i in range(len(calyx_boundary)))
    if abs(area) <= tolerance:
        raise ValueError("Calyx ring has zero projected area.")
    sign = 1 if area > 0 else -1
    center_loc = np.asarray(center_loc, dtype=float)
    if center_loc.shape != (3,) or not np.isfinite(center_loc).all():
        raise ValueError("Calyx ring must have a finite 3D center.")

    center_xz, circle_radius = _largest_inscribed_circle(boundary_locs_xz)

    # This creates a grid with edges roughly twice the length of the spacing of the calyx boundary
    boundary_edge_lens = np.linalg.norm(np.roll(boundary_locs_xz_np, -1, axis=0) - boundary_locs_xz_np, axis=1)
    avg_boundary_edge_len = np.mean(boundary_edge_lens)
    spacing = 2.0 * avg_boundary_edge_len
    n_grid = math.ceil(2 * circle_radius / spacing)

    avg_y = np.array(boundary_locs_y).mean()
    center_y = avg_y + 4.0
    def is_inside_circle(point_xz):
        # Find the closest point on the boundary and see if the distance to that point from
        # the center is less than that distance
        dist_boundary = np.linalg.norm(boundary_locs_xz_np - point_xz, axis=1)
        closest_pt = np.argmin(dist_boundary)
        dist_point_center = np.linalg.norm(point_xz - center_xz)
        dist_bdry_point_center = np.linalg.norm(boundary_locs_xz_np[closest_pt] - center_xz)    
        if np.isclose(dist_bdry_point_center, 0):
            t_along = 0.0
        else:
            t_along = dist_point_center / dist_bdry_point_center
        y = (1 - t_along) * center_y + t_along * boundary_locs_y[closest_pt]
        return dist_point_center < dist_bdry_point_center - avg_boundary_edge_len, y

    grid_extent = math.ceil(n_grid / 2)
    center_vid = None
    indx_start_new_loc = len(vertex_locs)
    indx_start_new_uv = len(vertex_uvs)
    new_grid_vertex_ids = []
    for x in range(-grid_extent, grid_extent + 1):
        for z in range(-grid_extent, grid_extent + 1):
            point = center_xz + spacing * np.array([x, z])
            b_inside, y = is_inside_circle(point)
            if b_inside:
                if x == 0 and z == 0:
                    topology.bottom_vertex = len(vertex_locs)
                new_grid_vertex_ids.append(len(vertex_locs))
                vertex_locs.append([point[0], y, point[1]])
                vertex_uv_ids.append([len(vertex_uvs)])
                vertex_uvs.append(texture_map_labels.circle_centers[1])
                boundary_locs_xz.append([point[0], point[1]])
                boundary_locs_y.append(y)
    points_xz = np.asarray(boundary_locs_xz)
    # Neaten up the calyx boundary circle so that the delauny works better - this doesn't
    #. actually move the vertex locs, it's just for triangulation
    for indx in range(0, len(calyx_boundary)):
        theta = np.atan2(points_xz[indx][1] - center_xz[1], points_xz[indx][0] - center_xz[0])
        #print(f"before {points_xz[indx]}", end=" ")
        points_xz[indx, 0] = circle_radius * math.cos(theta) + center_xz[0]
        points_xz[indx, 1] = circle_radius * math.sin(theta) + center_xz[1]
        #print(f"after {points_xz[indx]}")
    # Create triangles based on the delaunay triangulation of the points in the xz-plane.
    triangles_vid, traingles_uvid = _delaunay_patch(points_xz, calyx_boundary, calyx_uv_boundary, v_offset=indx_start_new_loc, v_uv_offset=indx_start_new_uv)

    for tri in triangles_vid:
        n_faces = len(face_vertex_ids)
        topology.face_lists["bottom"].add(n_faces)
        face_vertex_ids.append(tri)
    for tri in traingles_uvid:
        face_vertex_uv_ids.append(tri)

    new_mesh = mn.meshFromFacesVerts(
        np.array(face_vertex_ids), np.array(vertex_locs), duplicateNonManifoldVertices=False
    )
    # Create the new adjacency structure for the rebuilt mesh
    edge_adj = create_adjacency_structure(mesh=new_mesh, no_cross_vs=set())
    vertex_locs = _smooth_boundary(edge_adj=edge_adj, vertex_locs=vertex_locs, boundary_vs=calyx_boundary, iterations=6)

    vertex_uvs_np = np.array(vertex_uvs)
    calyx_uv_boundary_uv = vertex_uvs_np[calyx_uv_boundary, :]
    # Distance to circle of current boundary
    dist_circle = np.linalg.norm(calyx_uv_boundary_uv - texture_map_labels.circle_centers[1], axis=1)
    min_radius = np.min(dist_circle)
    for uv_bdry_id in calyx_uv_boundary:
        direction = vertex_uvs_np[uv_bdry_id] - texture_map_labels.circle_centers[1]
        direction /= np.linalg.norm(direction)
        vertex_uvs[uv_bdry_id] = texture_map_labels.circle_centers[1] + min_radius * direction
    
    _place_calyx_vertices_uv(topology=topology,
                             mesh=new_mesh,
                             edge_adj=edge_adj,
                             new_vertex_uv=vertex_uvs, 
                             new_vertex_uv_id=vertex_uv_ids)

    return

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

    ring = topology.seams["calyx"].vertex_ids
    ring_uv = [vert_uv_ids[vid][0] for vid in ring]

    topology.bottom_vertex = -1
    topology.face_lists["bottom"] = topology.face_lists["bottom"] - set(calyx_faces)
    mesh_back = _remove_and_renumber(topology=topology,
                                     vertex_loc=vertex_loc,
                                     vertex_uv=vertex_uv,
                                     vertex_normals=vertex_normals,
                                     vertex_uv_ids=vert_uv_ids,
                                     face_triangles=face_triangles,
                                     face_uv_triangles=face_uv_triangles,
                                     face_norm_triangles=face_norm_triangles,
                                     kill_faces=calyx_faces,
                                     kill_vs=calyx_vs
                                     )
    new_vertex_loc, new_vertex_uv, new_vertex_norm, new_vertex_uv_ids, new_face_triangles, new_face_uv_triangles, new_face_normals = mesh_back

    ring = topology.seams["calyx"].vertex_ids
    ring_uv = [new_vertex_uv_ids[vid][0] for vid in ring]
        
    _grid_patch(topology=topology,
                vertex_locs=new_vertex_loc,
                vertex_uvs=new_vertex_uv,
                vertex_uv_ids=new_vertex_uv_ids,
                face_vertex_ids=new_face_triangles,
                face_vertex_uv_ids=new_face_uv_triangles,
                calyx_boundary=ring,
                calyx_uv_boundary=ring_uv,
                center_loc=topology.seams["calyx"].center
                )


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
    output_seams = output_path.with_name(output_path.stem + "_seam_topology.json")  
    with output_seams.open("w", encoding="utf-8") as stream:
        json.dump(topology.to_dict(), stream)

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
