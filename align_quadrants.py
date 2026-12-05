"""
Align two meshes by aligning patches, then smoothing the seams.
To create the patches:
- The first patch is the top cap. It is defined by a ring of vertices around the shoulder of the top of the sphere.
 it has a center point. The center points of the two meshes should be aligned. The top seam is parameterized by
 edge lengths around the seam.
 - the second patch is the bottom cap. It is defined by a ring of vertices around the shoulder of the bottom of the sphere. It also has a center point, and the bottom seam is parameterized by edge lengths around the seam.
. It also has a center point. 
- the third and fourth patches are made by dividing the midsection of the sphere along a vertical seam that connects
the starting points of the top and bottom seams. The other half of the midsection is defined similarly, but from the mid point
of the top and bottom sides. 
For the top and bottom caps first map the boundary to a circle in the plane, with the center point of the origin.
Do this for both of the meshes. This defines a correspondence between the vertices in the top cap of the two meshes.
Do the same for the bottom cap.
Do the same thing for the two side patches, except map them to a rectangle in the plane, with the vertical seam along one edge.

When reading in the meshes read in just the vertices and the faces, ignoring any duplicate vertices or other attributes.
"""


import argparse
import argparse
from os import path
import json
from pathlib import Path

from scipy.sparse import coo_matrix, csc_array
from scipy.sparse.linalg import spsolve


from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm
import numpy as np
from MeshLabCleanup import color_mesh_by_seams
from filename_fixing import write_material_file
from seam_topology import SeamTopology
from uv_texture import _geodesic
from obj_geometry import create_adjacency_structure, read_mesh_no_textures, read_obj, write_obj
from projection_routines import place_in_circle, place_in_square, label_vs_and_fs
from normalize_uv_projection import _warp_texture
from project_surface import SurfaceLocator


def _define_quadrant(mesh: mm.Mesh, edge_adjacency, seam_vertices: list[int], center_vertex: int):
    """ Using the graph adjacency do a breadth first search starting from the center vertex to define each quadrant patch. 
    The search should stop when it reaches the seam vertices. Return the list of vertices that belong to the each quadrant patch. """
    from collections import deque
    
    visited = set()
    queue = deque([center_vertex])
    cap_vertices = []

    while queue:
        v = queue.popleft()
        if v in visited:
            continue
        visited.add(v)
        if v in seam_vertices:
            continue
        cap_vertices.append(v)
        for neighbor, _ in edge_adjacency[v]:
            if neighbor not in visited:
                queue.append(neighbor)

    return cap_vertices


def _define_second_side_seam(mesh: mm.Mesh, seam_vertices: list[int], start_vertex: int, end_vertex: int):
    """ Using the graph adjacency do a breadth first search starting from the start vertex to define the second side seam patch. 
    The search should continue until it reaches the end vertex or a seam vertex, but should not cross a seam vertex. Return the list of vertices that belong to the second side seam patch. """
    edge_adjacency = create_adjacency_structure(mesh, no_cross_vs=set())
    seam_vertices = set(seam_vertices)
    if start_vertex in seam_vertices:
        seam_vertices.remove(start_vertex)
    if end_vertex in seam_vertices:
        seam_vertices.remove(end_vertex)
    get_seam = _geodesic(adjacency=edge_adjacency, v1=start_vertex, v2=end_vertex, no_cross_vs=seam_vertices)
    
    return edge_adjacency, get_seam[0]


def _project_patches(mesh: mm.Mesh, seam_topology: SeamTopology, face_vertex_ids: list[list[int]]):
    """ Define the new seam, then project each of the four patches onto the plane. """

    # Top and bottom seams
    top_seam_vs = seam_topology.seams["top"].vertex_ids
    bottom_seam_vs = seam_topology.seams["bottom"].vertex_ids

    # Label vertices and faces into calyx, top, and middle regions based on the original UVs and faces
    # Note that vertices will show up in multiple regions if they are shared across faces
    labels = label_vs_and_fs(mesh=mesh, seam_topology=seam_topology)
    bottom_vs, bottom_fs, top_vs, top_fs, middle_vs, middle_fs, bottom_vid, edge_adjacency = labels

    v_id = mm.VertId(seam_topology.bottom_vertex)

    adjacent_faces = []

    # Iterate over all outgoing half-edges originating at v_id
    for edge in mm.orgRing(mesh.topology, v_id):
        face = mesh.topology.left(edge)
        # Check if valid (boundary edges may not have a left face)
        if face.valid():
            adjacent_faces.append(face)
            assert(face.get() in bottom_fs)

    # Extract integer indices if needed
    face_indices = [f.get() for f in adjacent_faces]
    for f in bottom_fs:
        for v in face_vertex_ids[f]:
            if v == seam_topology.bottom_vertex:
                print(f"Found bottom vertex in face {f}: {v}")

    # Now project the top and bottom caps to circles and the side patches to squares
    top_circle = place_in_circle(mesh=mesh, 
                                 edge_adjacency=edge_adjacency, 
                                 boundary_vs=top_seam_vs, 
                                 inside_vs=top_vs, 
                                 center=seam_topology.top_vertex,
                                 radius=1.0)
    bottom_circle = place_in_circle(mesh=mesh, 
                                    edge_adjacency=edge_adjacency, 
                                    boundary_vs=bottom_seam_vs, 
                                    inside_vs=bottom_vs, 
                                    center=bottom_vid,
                                    radius=1.0)
    corners = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    side_patch = place_in_square(mesh=mesh,
                                 seam_topology=seam_topology,
                                 face_vertex_indices=face_vertex_ids,
                                 edge_adjacency=edge_adjacency,
                                 inside_vs=middle_vs,
                                 corners=corners)

    return (top_circle, top_fs), \
           (bottom_circle, bottom_fs), \
           (side_patch, middle_fs)


def _place_vertices(mesh: mm.Mesh, 
                    mesh_vertex_uv: np.array,
                    mesh_faces: list[list[int]],
                    mesh_faces_uv: list[list[int]],
                    mesh_patches: tuple[dict, list[int]],
                    canonical_mesh: mm.Mesh, 
                    canonical_vertex_uv: np.array,
                    canonical_faces: list[list[int]],
                    canonical_faces_uv: list[list[int]],
                    canonical_patches: tuple[np.array, dict, list[int]],
                    which_patch):
    # For each patch, figure out which vertex the canonical mesh vertx is closest to in the
    #. plane and set it to that vertex. The mesh is dense enough that there's no point in doing
    # barycentric projection would be overkill.
    mesh_patch_data, mesh_patch_faces = mesh_patches[0], mesh_patches[1]
    mesh_locs = mesh_patch_data[0]
    mesh_map_row_to_vid = mesh_patch_data[2]
    mesh_bdry_list = mesh_patch_data[3]
    mesh_inside_vs = mesh_patch_data[4]

    canonical_patch_data, canonical_patch_faces = canonical_patches[0], canonical_patches[1]
    canonical_locs = canonical_patch_data[0]
    canonical_map_row_to_vid = canonical_patch_data[2]
    canonical_bdry_list = canonical_patch_data[3]
    canonical_inside_vs = canonical_patch_data[4]

    # Map the vertex id to the uv id for the mesh patch via the faces
    map_uv_vs_mesh = {}
    for face_id in mesh_patch_faces:
        for vid, uv_id in zip(mesh_faces[face_id], mesh_faces_uv[face_id]):
            map_uv_vs_mesh[vid] = uv_id

    # Map the vertex id to the uv id for the canonical mesh patch
    map_uv_vs_canonical = {}
    for face_id in canonical_patch_faces:
        for vid, uv_id in zip(canonical_faces[face_id], canonical_faces_uv[face_id]):
            map_uv_vs_canonical[vid] = uv_id

    # Check that all the vertices in the face patch are in the map row to index mapping
    n_inside = len(mesh_inside_vs)
    inside_start = len(mesh_map_row_to_vid) - n_inside
    for indx, loc in enumerate(canonical_locs):
        # Figure out which of the mesh_locs the loc is closest to
        x_dist = mesh_locs[:, 0] - loc[0]
        y_dist = mesh_locs[:, 1] - loc[1]
        dist = x_dist**2 + y_dist**2
        which_vid_on_canonical = canonical_map_row_to_vid[indx]
        which_row_indx = np.argmin(dist)
        which_vid_on_mesh = mesh_map_row_to_vid[which_row_indx]
        loc_on_mesh = mesh.points[mm.VertId(which_vid_on_mesh)]
        new_loc = mm.Vector3f(loc_on_mesh[0], loc_on_mesh[1], loc_on_mesh[2])
        canonical_mesh.points[mm.VertId(which_vid_on_canonical)] = new_loc  

        # boundary vs should go to boundary uvs
        # Cheating a bit here - the boundary vertices are in the first part of the list
        if which_vid_on_canonical in canonical_bdry_list:
            dist[inside_start:] = np.inf
        which_row_indx = np.argmin(dist)
        which_vid_on_mesh = mesh_map_row_to_vid[which_row_indx]

        mesh_uv_vid = map_uv_vs_mesh[which_vid_on_mesh]
        uv_loc = mesh_vertex_uv[mesh_uv_vid]
        if which_patch == "middle":
            uv_loc[0] = loc[0]
            uv_loc[1] = loc[1]
            continue
        canonical_uv_vid = map_uv_vs_canonical[which_vid_on_canonical]
        canonical_vertex_uv[canonical_uv_vid] = uv_loc

    canonical_mesh.invalidateCaches()


def _place_vertices_uv(mesh: mm.Mesh, 
                        mesh_vertex_uv: np.array,
                        mesh_faces: list[list[int]],
                        mesh_faces_uv: list[list[int]],
                        canonical_mesh: mm.Mesh, 
                        canonical_vertex_uv: np.array,
                        canonical_faces: list[list[int]],
                        canonical_faces_uv: list[list[int]]):
    # Map the vertex id to the uv id for the mesh patch via the faces
    map_uv_vs_mesh = {}
    for indx, face_vid in enumerate(mesh_faces):
        face_uv_id = mesh_faces_uv[indx]
        for vid, uv_id in zip(face_vid, face_uv_id):
            map_uv_vs_mesh[uv_id] = vid

    # Map the vertex id to the uv id for the canonical mesh patch
    map_uv_vs_canonical = {}
    for indx, face_vid in enumerate(canonical_faces):
        face_uv_id = canonical_faces_uv[indx]
        for vid, uv_id in zip(face_vid, face_uv_id):
            map_uv_vs_canonical[uv_id] = vid

    for indx, loc in enumerate(canonical_vertex_uv):
        # Figure out which of the mesh_locs the loc is closest to
        x_dist = mesh_vertex_uv[:, 0] - loc[0]
        y_dist = mesh_vertex_uv[:, 1] - loc[1]
        dist = x_dist**2 + y_dist**2
        which_vid_on_canonical = map_uv_vs_canonical[indx]
        which_uv_indx = int(np.argmin(dist))
        which_vid_on_mesh = map_uv_vs_mesh[which_uv_indx]
        loc_on_mesh = mesh.points[mm.VertId(which_vid_on_mesh)]
        new_loc = mm.Vector3f(loc_on_mesh[0], loc_on_mesh[1], loc_on_mesh[2])
        canonical_mesh.points[mm.VertId(which_vid_on_canonical)] = new_loc  

    canonical_mesh.invalidateCaches()



def _copy_texture(texture_path: Path, 
                  topology: SeamTopology,
                  vertex_uv_in_mesh: np.array, 
                  vertex_uv_in_canonical: np.array, 
                  face_uv_triangles: np.array, 
                  output_texture: Path):
    # Do the actual texture copy
    f_failed = _warp_texture(texture_path=texture_path, 
                             output_texture=output_texture, 
                             original_uvs=vertex_uv_in_mesh, 
                             normalized_uvs=vertex_uv_in_canonical, 
                             faces=face_uv_triangles)
    vt_count = [[] for _ in range(len(vertex_uv_in_canonical))]
    for face in face_uv_triangles:
        for vt_id in face:
            vt_count[vt_id].append(face)
    if f_failed:
        for face in f_failed:
            if face in topology.face_lists["top"]:
                print(f"Face {face} is in top face list")
            if face in topology.face_lists["bottom"]:
                print(f"Face {face} is in bottom face list")
            if face in topology.face_lists["middle"]:
                print(f"Face {face} is in middle face list")
            if face in topology.face_lists["left_side_seam"]:
                print(f"Face {face} is in left side seam face list")
            if face in topology.face_lists["right_side_seam"]:
                print(f"Face {face} is in right side seam face list")
                """
            for vid, v_t_id in zip(face_triangles[face], face_uv_triangles[face]):
                uv_loc = vertex_uv_in_canonical[v_t_id]
                print(f" Failed vertex {vid} with UV {v_t_id} {float(uv_loc[0]), float(uv_loc[1])}")
                if vid in topology.seams["top"].vertex_ids:
                    print(f" Vertex {vid} is in top seam")
                if vid in topology.seams["bottom"].vertex_ids:
                    print(f" Vertex {vid} is in bottom seam")
                if vid in topology.seams["side"].vertex_ids:
                    print(f" Vertex {vid} is in side seam")
                    """
        print(f"Failed to warp {len(f_failed)} faces: {f_failed}")



def _refine_fit(mesh_vertex_locs, mesh_face_triangles, canonical_vertex_locs, canonical_face_triangles, poles: list[int]):
    """Average neighbors and project each free vertex onto its scan half."""

    locator = SurfaceLocator(mesh_vertex_locs, mesh_face_triangles)
    edges = np.concatenate((canonical_face_triangles[:, [0, 1]], canonical_face_triangles[:, [1, 2]], canonical_face_triangles[:, [2, 0]]))
    edges.sort(axis=1)
    edges = np.unique(edges, axis=0)
    n_vertices_canonical = canonical_vertex_locs.shape[0]
    graph = coo_matrix(
        (np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
        shape=(n_vertices_canonical, n_vertices_canonical),
    ).tocsr()
    graph = graph.tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    if np.any(degree == 0):
        raise ValueError("The canonical mesh has isolated vertices.")

    refined = canonical_vertex_locs.copy()
    indices = np.setdiff1d(np.arange(len(canonical_vertex_locs)), poles)
    for _ in range(6):
        refined[indices] = (graph[indices] @ refined) / degree[indices, None]
        for vertex in indices:
            face, weights, projected = locator.locate(refined[vertex])
            # point = weights @ locator.triangles[face]
            refined[vertex, :] = projected
    return refined


def align_meshes(input_path: Path, output_path: Path, canonical_path: Path):
    """ Read in the meshes (no uv coordinates) and the seam topologies then patch each"""
    mesh = read_mesh_no_textures(input_path)
    canonical_mesh = read_mesh_no_textures(canonical_path)
    # Read the seam topologies for both meshes
    seam_path = input_path.with_name(input_path.stem + "_seam_topology.json")
    with seam_path.open(encoding="utf-8") as stream:
        mesh_topology = SeamTopology.from_dict(json.load(stream))
    canonical_seam_path = canonical_path.with_name(canonical_path.stem + "_seam_topology.json")
    with canonical_seam_path.open(encoding="utf-8") as stream:
        canonical_topology = SeamTopology.from_dict(json.load(stream))

    # Read in the mesh
    mesh_parts = read_obj(input_path)
    mesh_vertex_loc, mesh_vertex_uv, mesh_vert_uv_ids, mesh_vertex_normals, mesh_face_triangles, mesh_face_uv_triangles, mesh_face_norm_triangles, mtllibs = mesh_parts
    mesh = mn.meshFromFacesVerts(
        mesh_face_triangles.astype(np.int32), mesh_vertex_loc.astype(np.float32), duplicateNonManifoldVertices=False
    )
    # Where the seams are
    #color_mesh_by_seams(input_path=input_path,
    #                    mesh=mesh,
    #                    output_path=output_path.with_suffix(".ply"))
    # All the projection data plus the face vertices
    #mesh_projected = _project_patches(mesh=mesh, seam_topology=mesh_topology, face_vertex_ids=mesh_face_triangles)

    # Read in the canonical mesh
    canonical_mesh_parts = read_obj(canonical_path)
    vertex_loc, vertex_uv_canonical, vert_uv_ids, vertex_normals, face_triangles, face_uv_triangles, face_norm_triangles, mtllibs = canonical_mesh_parts
    # Move and center it on the original mesh, just for visualization purposes
    mesh_center = np.mean(vertex_loc.astype(np.float32), axis=0)
    mesh_scale = mesh_topology.ymax - mesh_topology.ymin
    vertex_loc = vertex_loc.astype(np.float32) * mesh_scale + mesh_center
    canonical_mesh = mn.meshFromFacesVerts(
        face_triangles.astype(np.int32), vertex_loc.astype(np.float32), duplicateNonManifoldVertices=False
    )
    # canonical_mesh_projected = _project_patches(mesh=canonical_mesh, seam_topology=canonical_topology, face_vertex_ids=face_triangles)
    patch = ("top", "bottom", "middle")

    _place_vertices_uv(mesh=mesh,
                        mesh_vertex_uv=mesh_vertex_uv, 
                        mesh_faces=mesh_face_triangles,
                        mesh_faces_uv=mesh_face_uv_triangles,
                        canonical_mesh=canonical_mesh, 
                        canonical_vertex_uv=vertex_uv_canonical, 
                        canonical_faces_uv=face_uv_triangles,
                        canonical_faces=face_triangles,
                        )

    new_canonical_vert_locs = _refine_fit(mesh_vertex_locs=mn.getNumpyVerts(mesh),
                                            mesh_face_triangles=mesh_face_triangles,
                                            canonical_vertex_locs=mn.getNumpyVerts(canonical_mesh),
                                            canonical_face_triangles=face_triangles,
                                            poles = [canonical_topology.top_vertex, canonical_topology.bottom_vertex])
    
    #for which_patch, patch_mesh, patch_canonical in zip(patch, mesh_projected, canonical_mesh_projected):
    #    print("Patch alignment started for a new patch")
    #    _place_vertices(mesh=mesh,
    #                    which_patch=which_patch,
    #                    mesh_patches=patch_mesh, 
    #                    mesh_vertex_uv=mesh_vertex_uv, 
    #                    mesh_faces=mesh_face_triangles,
    #                    mesh_faces_uv=mesh_face_uv_triangles,
    #                    canonical_mesh=canonical_mesh, 
    #                    canonical_patches=patch_canonical,
    #                    canonical_vertex_uv=vertex_uv_canonical, 
    #                    canonical_faces_uv=face_uv_triangles,
    #                    canonical_faces=face_triangles)
    #    mm.saveMesh(canonical_mesh, str(output_path.with_suffix(".ply")))

    texture_path = output_path.with_suffix(".jpg")
    # Copy the texture file over 
    if input_path.with_suffix(".jpg").exists():
        import shutil
        shutil.copy(input_path.with_suffix(".jpg"), texture_path)
    #_copy_texture(texture_path=input_path.with_suffix(".jpg"), 
    #              topology=canonical_topology,
    #              vertex_uv_in_mesh=vertex_uv_canonical,
    #              vertex_uv_in_canonical=vertex_uv_canonical,
    #              face_uv_triangles=face_uv_triangles,
    #              output_texture=texture_path)

    output_material = output_path.with_suffix(".mtl")
    write_material_file(output_material, texture_path.name)

    verts = mn.getNumpyVerts(canonical_mesh)
    write_obj(output_path=output_path,
              vertex_locs=new_canonical_vert_locs,
              uv_verts=vertex_uv_canonical,
              vertex_normals=vertex_normals,
              triangles=face_triangles,
              uv_triangles=face_uv_triangles,
              face_norm_triangles=face_norm_triangles,
              texture_name=texture_path.name,
              material_name=output_material.name)


def main() -> None:
    root = Path("/Users/cindygrimm/PycharmProjects/data/ScannedModels")
    scan = root / "ProsserEnvyApples"
    parser = argparse.ArgumentParser(description="Align a canonical apple mesh to a normalized scan.")
    parser.add_argument("input", nargs="?", type=Path, default=scan / "CalyxRemoved/Envy_001_FullRes.obj")
    parser.add_argument("canonical", nargs="?", type=Path, default=root / "Canonical/apple_fullres.obj")
    parser.add_argument("output", nargs="?", type=Path, default=scan / "AlignedMeshes/Envy_001_FullRes.obj")
    args = parser.parse_args()
    align_meshes(args.input, args.output, args.canonical)


if __name__ == "__main__":
    main()