"""
Align two meshes by aligning the top and bottom circles, and the middle (a square wrapped around the middle)
To create the patches:
- The first patch is the top cap. It is defined by a ring of vertices around the shoulder of the top of the sphere.
-- It has a center point at the bottom of where the stem joints
-- The top seam is parameterized by edge length around the seam.
- The second patch is the bottom cap. It is defined by a ring of vertices around the shoulder of the bottom of the sphere. I
 -- The assumption is that the calyx region was removed from the mesh (see remove_calyx) and replaced with a grid of vertices. 
 -- The center of this grid of vertices defines the center point of the bottom cap.
 -- The bottom seam boundary is also parameterized by edge lengths around the seam.
- The middle patch is defined by splitting the mesh along the seam from the top seam to the bottom seam. This is unrolled into a diamond

The alignment assumes that both the canonical mesh sphere and the input mesh have their texture maps defined as given
in the TextureMapLabels class (see make_mesh_canonical.py and normalize_uv_projection.py). 

The initial correspondence is defined by mapping each vertex in the canonical apple to a mesh vertex by finding the
closest vertex in texture map space. 

After the initial mapping, the alignment is refined by moving each canonical vertex to the center of its neighbors (leaving
the pole vertices in place) then re-projecting the vertices onto the original mesh.

After the alignment is complete, the texture map is re-sampled by mapping each pixel in the canonical texture map to
the aligned surface then grabbing the original mesh's texture pixel from there.
"""


import argparse
import argparse
from os import path
import json
from pathlib import Path

from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm
import numpy as np
from filename_fixing import write_material_file
from seam_topology import SeamTopology
from obj_geometry read_obj, write_obj
from project_surface import SurfaceLocator, texture_map_labels


def _place_vertices_uv(mesh: mm.Mesh, 
                        mesh_vertex_uv: np.array,
                        mesh_faces: list[list[int]],
                        mesh_faces_uv: list[list[int]],
                        canonical_mesh: mm.Mesh, 
                        canonical_vertex_uv: np.array,
                        canonical_faces: list[list[int]],
                        canonical_faces_uv: list[list[int]]):
    """ find the closest uv coordinate in mesh for each vertex in the canonical mesh
    Only trick part is that the seam vertices can lie on one or more boundaries; but it doesn't matter which
    uv vertex is picked because the 3D location is the same on the seams"""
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


def _refine_fit(mesh_vertex_locs, mesh_face_triangles, canonical_vertex_locs, canonical_face_triangles, poles: list[int]):
    """Average neighbors and project each free vertex back onto the original mesh."""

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
    for _ in range(2):
        refined[indices] = (graph[indices] @ refined) / degree[indices, None]
        last_refined = refined.copy()
        for vertex in indices:
            face, weights, projected = locator.locate(refined[vertex])
            # point = weights @ locator.triangles[face]
            refined[vertex, :] = projected

        # How much did the vertices move in this iteration?
        max_displacement = np.max(np.linalg.norm(refined - last_refined, axis=1))
        print(f"Max displacement in this iteration: {max_displacement}")
        print(f"Mean displacement in this iteration: {np.mean(np.linalg.norm(refined - last_refined, axis=1))}")
        if max_displacement < 1e-6:
            break
    return refined


def _copy_texture(mesh_vertex_locs, mesh_face_triangles, 
                  mesh_uv_locs, mesh_uv_triangles,
                  img_original: np.ndarray, img_target: np.ndarray, 
                  canonical_path: Path,
                  canonical_vertex_locs, 
                  canonical_face_triangles):
    """For each pixel in the canonical texture map, get it's barycentric coords wrt the face it lies in, use
    this to calculate the 3D location on the mesh, then use THAT location to find the corresponding face and bary
    coords the point lies in on the original mesh. Use that face id and bary coords to grab a pixel"""

    # For figuring out which face on the original mesh the point lies in.
    locator = SurfaceLocator(mesh_vertex_locs, mesh_face_triangles)

    # For mapping from a pixel coordinate in the canonical mesh to a point on the canonical mesh, morphed to match the original mesh
    face_id_path = canonical_path.with_name(f"{canonical_path.stem}_{img_original.shape[0]}_face_id.npy")
    face_ids = np.load(face_id_path, allow_pickle=False)
    face_bary_path = canonical_path.with_name(f"{canonical_path.stem}_{img_original.shape[0]}_face_barycoords.npy")
    face_bary_coords = np.load(face_bary_path, allow_pickle=False)

    # Map each pixel in the canonical image to a point on the canonical mesh
    canonical_triangles = canonical_vertex_locs[canonical_face_triangles]
    uv_triangles = mesh_uv_locs[mesh_uv_triangles]
    for x in img_target.shape[0]:
        for y  in img_target.shape[1]:
            fid = face_ids[x, y]
            barys = face_bary_coords[x, y]
            point_3d = barys @ canonical_triangles[fid]
            mesh_face_id, mesh_barys, _ = locator.locate(point_3d)
            uv_loc = mesh_barys @ uv_triangles[mesh_face_id]
            u = uv_loc[0] * img_original.shape[0]
            v = uv_loc[1] * img_original.shape[1]
            img_target[x, y] = img_original[u, v]


def align_meshes(input_path: Path, output_path: Path, canonical_path: Path):
    """ Read in the mesh and align the canonical mesh with it"""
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

    source_texture_path = input_path.with_suffix(".jpg")    
    texture_path = output_path.with_suffix(".jpg")
    # Read in the first image, create the second
    Image source_image = 
    # Copy the texture file over 
    if input_path.with_suffix(".jpg").exists():
        import shutil
        shutil.copy(input_path.with_suffix(".jpg"), texture_path)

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