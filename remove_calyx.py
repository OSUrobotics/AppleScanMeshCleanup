"""Split a textured OBJ at its saved calyx ring and grid-patch the remaining apple."""

import argparse
import json
from pathlib import Path
from PIL import Image

from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm


import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from seam_topology import SeamTopology
from obj_geometry import create_adjacency_structure, read_obj, read_texture, write_obj, bfs_graph
from filename_fixing import write_material_file
from patch_stem_calyx_ring import _color_mesh_by_vertex_type
from uv_texture import _CAP_CENTERS, _CAP_RADIUS


def _remove_and_renumber(vertex_loc: np.ndarray, 
                         vertex_uv: np.ndarray, 
                         vertex_normals: np.ndarray, 
                         vertex_uv_ids: np.ndarray,
                         face_triangles: np.ndarray, 
                         face_uv_triangles: np.ndarray,
                         face_norm_triangles: np.ndarray,
                         topology: SeamTopology | None,
                         kill_faces: set[int],
                         kill_vs: set[int]
                         ):
    """ We should not be removing vertices in any of the existing seams"""
    if topology != None:
        for seam_name, seam in topology.seams.items():
            for vid in seam.vertex_ids:
                if vid in kill_vs:
                    print(f"Deleting vertex {vid} in seam {seam_name}")

    """ Remove the faces (and the adjacent vertices) from the mesh and renumber the remaining vertices and faces."""
    # Keep shared boundary vertices that are still referenced by retained faces.
    # Get all the vertices adjacent to the calyx faces that are not in the calyx ring
    all_vs = [v for v in range(0, vertex_loc.shape[0])]
    keep_fs = set(range(0, face_triangles.shape[0])) - kill_faces
    keep_vs = set(all_vs) - kill_vs

    # The vertices can just track which ones are not in the kill set
    map_vs = {}  # Keep track of new vertex ids for renumbering
    count = 0
    new_vertex_loc = []
    new_vertex_uv_ids = []
    for v in sorted(keep_vs):
        map_vs[v] = count
        new_vertex_loc.append(vertex_loc[v, :])
        new_vertex_uv_ids.append([])
        for uv_id in vertex_uv_ids[v]:
            new_vertex_uv_ids[-1].append(uv_id)
        count += 1

    if topology != None:
        topology.renumber_seams(map_vs)

    # The uvs need to be renumbered based on if they're in a kept face
    kept_uvs = set([uv for f in keep_fs for uv in face_uv_triangles[f]])
    map_uvs_vs = {}  # Keep track of new vertex ids for renumbering
    count_vt = 0
    new_vertex_uv = []
    for vt in sorted(kept_uvs): 
        map_uvs_vs[vt] = count_vt
        new_vertex_uv.append(vertex_uv[vt])
        count_vt += 1

    for uv_ids in new_vertex_uv_ids:
        for indx, v_uv in enumerate(uv_ids):
            uv_ids[indx] = map_uvs_vs[v_uv]

    # Now the normals - there may be no normals at all
    kept_vnorms = set([vn for f in keep_fs for vn in face_norm_triangles[f]])
    map_norm_vs = {}  # Keep track of new vertex ids for renumbering normals
    count_vn = 0
    new_vertex_norm = []
    for vn in kept_vnorms:
        map_norm_vs[vn] = count_vn
        new_vertex_norm.append(vertex_normals[vn])
        count_vn += 1

    map_fs = {} 
    count_f = 0  # Keep track of new face ids for renumbering
    new_face_triangles = []
    new_face_uv_triangles = []
    new_face_normals = []
    for f_idx in sorted(keep_fs):
        map_fs[f_idx] = count_f
        new_face_triangles.append([map_vs[vid] for vid in face_triangles[f_idx]])
        new_face_uv_triangles.append([map_uvs_vs[uv] for uv in face_uv_triangles[f_idx]])
        new_face_normals.append(face_norm_triangles[f_idx])
        count_f += 1

    if topology != None:
        topology.renumber_faces(map_fs)
    return (new_vertex_loc, new_vertex_uv, new_vertex_norm, new_vertex_uv_ids, new_face_triangles,
            new_face_uv_triangles, new_face_normals)


def _calyx_faces(mesh: mm.Mesh, topology: SeamTopology, face_triangles: np.ndarray):
    """Return the calyx ring and faces connected to the bottom without crossing it."""


    ring = topology.seams["calyx"].vertex_ids
    no_cross_vs = set(ring)
    edge_adj = create_adjacency_structure(mesh, no_cross_vs)
    calyx_vs = bfs_graph(adjacency=edge_adj, start=topology.bottom_vertex, no_cross_vs=no_cross_vs)
    calyx_vs = set(calyx_vs)
    # Get all the faces attached to the vertices
    calyx_fs = set()
    for f, verts in enumerate(face_triangles):
        if verts[0] in calyx_vs or verts[1] in calyx_vs or verts[2] in calyx_vs:
            calyx_fs.add(f)
    return ring, calyx_fs, calyx_vs


def cutout_calyx_and_save(input_path: Path, output_path: Path, seam_path: Path):
    """Find the component inside the ring without relying on seam vertex order."""
    input_path, output_path = Path(input_path), Path(output_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input mesh not found: {input_path}")
    if input_path.suffix.lower() != ".obj" or output_path.suffix.lower() != ".obj":
        raise ValueError("Input and output meshes must be OBJ files.")
    seam_file = seam_path / (input_path.stem + "_seam_topology.json")

    with seam_file.open(encoding="utf-8") as stream:
        topology = SeamTopology.from_dict(json.load(stream))

    if "calyx" not in topology.seams or "stem" not in topology.seams:
        raise ValueError("Seam topology must contain a calyx ring and a stem ring.")

    vertex_loc, vertex_uv, vert_uv_ids, vertex_normals, face_triangles, face_uv_triangles, face_norm_triangles, mtllibs = read_obj(input_path)
    mesh = mn.meshFromFacesVerts(
        face_triangles.astype(np.int32), vertex_loc.astype(np.float32), duplicateNonManifoldVertices=False
    )

    ring, calyx_faces, calyx_vs = _calyx_faces(mesh=mesh, 
                                                topology=topology,
                                                face_triangles=face_triangles)

    all_faces = [f for f in range(len(face_triangles))]
    all_vs = [v for v in range(len(vertex_loc))]
    kill_faces = set(all_faces) - set(calyx_faces)
    kill_vs = set(all_vs) - set(calyx_vs) - set(ring)

    if kill_vs.intersection(calyx_vs):
        raise ValueError("Kill vertices intersect with calyx vertices.")

    col_green = mm.Color(0, 255, 0)
    col_red = mm.Color(255, 0, 0)
    col_black = mm.Color(0, 0, 0)
    col_purple = mm.Color(128, 0, 128)
    all_seam_vs = set(topology.seams["top"].vertex_ids) | set(topology.seams["bottom"].vertex_ids)
    calyx_seam_vs = set(topology.seams["calyx"].vertex_ids)
    calyx_cutout_path = output_path.parent / (output_path.stem + "_seams.ply")
    _color_mesh_by_vertex_type(mesh, [(calyx_vs, col_green), (all_seam_vs, col_black), (calyx_seam_vs, col_purple)], output_path=calyx_cutout_path)
    mesh_back = _remove_and_renumber(topology=None,
                                     vertex_loc=vertex_loc,
                                     vertex_uv=vertex_uv,
                                     vertex_normals=vertex_normals,
                                     vertex_uv_ids=vert_uv_ids,
                                     face_triangles=face_triangles,
                                     face_uv_triangles=face_uv_triangles,
                                     face_norm_triangles=face_norm_triangles,
                                     kill_faces=kill_faces,
                                     kill_vs=kill_vs    
                                     )
    new_vertex_loc, new_vertex_uv, new_vertex_norm, new_vertex_uv_ids, new_face_triangles, new_face_uv_triangles, new_face_normals = mesh_back

    input_texture = read_texture(input_path.parent / mtllibs)
    calyx_texture = output_path.parent / input_texture.name
    if input_texture.resolve() != calyx_texture.resolve():
        # Cut out the top quarter of the image and save it out as the calyx texture
        # Take the square at 2 * width * _CAP_RADIUS from the top left corner
        # and rescale it to to 256x256
        input_image = Image.open(input_texture)
        width, height = input_image.size
        ll = int(2 * width * _CAP_RADIUS)

        top_left_square = input_image.crop((0, 0, ll, ll))
        top_left_square = top_left_square.resize((512, 512))
        top_left_square.save(calyx_texture)

    center = np.asarray(topology.seams["calyx"].center, dtype=float)
    new_vertex_loc = np.asarray(new_vertex_loc, dtype=float)
    new_vertex_loc[:, [0, 2]] -= center[[0, 2]]
    calyx_material = output_path.parent / (output_path.stem + ".mtl")
    write_material_file(calyx_material, calyx_texture.name)

    scl = 0.5 / _CAP_RADIUS
    for uv in new_vertex_uv:
        uv[0] = (uv[0] - _CAP_CENTERS[1][0]) * scl + 0.5
        uv[1] = (uv[1] - _CAP_CENTERS[1][1]) * scl + 0.5

    write_obj(
            output_path=output_path,
            vertex_locs=new_vertex_loc,
            uv_verts=new_vertex_uv,
            vertex_normals=new_vertex_norm,
            triangles=new_face_triangles,
            uv_triangles=new_face_uv_triangles,
            face_norm_triangles=new_face_normals,
            texture_name=calyx_texture.name,
            material_name=calyx_material.name
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default="/Users/cindygrimm/PycharmProjects/data/ScannedModels/ProsserEnvyApples/", help="Directory the paths are relative to")
    parser.add_argument("input", nargs="?", default="BlenderRebaked/Envy_002_FullRes.obj", type=Path, help="Rebaked textured OBJ")
    parser.add_argument("output", nargs="?", default="CalyxRemoved/Envy_002_FullRes.obj", type=Path, help="Output OBJ path")

    args = parser.parse_args()
    input_path = args.root_dir / args.input if args.root_dir is not None else args.input
    output_path = args.root_dir / args.output if args.root_dir is not None else args.output
    seam_path = args.root_dir / "NormalizedTexture" if args.root_dir is not None else Path("NormalizedTexture")

    print(f"Processing input: {input_path}")
    print(f"Processing output: {output_path}")
    print(f"Processing seam path: {seam_path}") 
    cutout_calyx_and_save(input_path, output_path, seam_path=seam_path)


if __name__ == "__main__":
    main()
