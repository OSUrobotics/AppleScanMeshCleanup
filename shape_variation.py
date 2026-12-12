"""Compute PCA shape variation from OBJ meshes with matching vertex topology.

Run ``python shape_variation.py analyze MESH_DIRECTORY shape_pca.npz`` to save
the mean shape, principal components, eigenvalues, and per-mesh weights.
Run ``python shape_variation.py generate shape_pca.npz COUNT OUTPUT_DIRECTORY``
to create random OBJ variations.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from obj_geometry import read_obj, write_obj
from filename_fixing import _split_filename_into_apple_type_and_number, write_material_file
from MeshLabCleanup import _run_meshlab_filter_script
from base_color import create_variation

import numpy as np


@dataclass(frozen=True)
class ShapePCA:
    """PCA data and the OBJ template needed to write generated meshes."""

    mean: np.ndarray
    components: np.ndarray
    explained_variance: np.ndarray
    weights: np.ndarray
    apple_name: str
    mesh_name: str
    apple_ids: list[int]
    template_name: str


def _mesh_paths(mesh_paths: str | Path | Iterable[str | Path]) -> list[Path]:
    if isinstance(mesh_paths, (str, Path)):
        source = Path(mesh_paths)
        if source.is_dir():
            paths = sorted(
                (path for path in source.iterdir() if path.is_file() and path.suffix.lower() == ".obj"),
                key=lambda path: path.name.casefold(),
            )
        else:
            paths = [source]
    else:
        paths = [Path(path) for path in mesh_paths]
    if len(paths) < 2:
        raise ValueError("At least two OBJ meshes are required to compute shape variation.")
    return paths


def _save_shape_pca(pca: ShapePCA, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if pca.apple_name not in output_path.name:
        output_path = output_path.parent / f"{pca.apple_name}_model.npz"
    with output_path.open("wb") as stream:
        np.savez_compressed(
            stream,
            mean=pca.mean,
            components=pca.components,
            explained_variance=pca.explained_variance,
            weights=pca.weights,
            apple_name=np.asarray(pca.apple_name, dtype=np.str_),
            apple_ids=np.asarray(pca.apple_ids, dtype=np.int_),
            mesh_name=np.asarray(pca.mesh_name, dtype=np.str_),
            template_name=np.asarray(pca.template_name, dtype=np.str_),
        )


def _keep_similar_to_original(
    pca: ShapePCA,
    which: int,
    closeness_scale: float = 0.2,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Reconstruct a sample after perturbing its saved PCA weights."""
    if rng is None:
        rng = np.random.default_rng()
    perturbation = rng.normal(size=len(pca.components)) * np.sqrt(pca.explained_variance) * closeness_scale
    return pca.mean + (pca.weights[which] + perturbation) @ pca.components


def _blend_between_two(
        pca: ShapePCA,
        which1: int,
        which2: int,
        blend_factor: float,
        noise: float = 0.0,
    ) -> np.ndarray:
    """Reconstruct a sample by blending between two saved PCA weights."""
    if not (0 <= blend_factor <= 1):
        raise ValueError("blend_factor must be between 0 and 1.")
    blended_weights = (1 - blend_factor) * pca.weights[which1] + blend_factor * pca.weights[which2]
    if noise != 0.0:
        blended_weights += np.random.normal(scale=noise, size=blended_weights.shape)
    return pca.mean + blended_weights @ pca.components


def compute_shape_variation(
    mesh_paths: str | Path | Iterable[str | Path],
    output_path: str | Path,
) -> ShapePCA:
    """Fit PCA to OBJ vertex positions and save the model and sample weights.

    ``mesh_paths`` may be a directory of OBJ files, one path per mesh, or an
    iterable of paths. All meshes must have identical face indices and vertex
    ordering.
    """
    output_path = Path(output_path)
    paths = _mesh_paths(mesh_paths)
    template_mesh_parts = read_obj(paths[0])
    all_vertices = [template_mesh_parts[0]]

    mesh_name_parts = paths[0].name.split("_")
    mesh_name = mesh_name_parts[2].split(".")[0]

    apple_name, first_apple_id = _split_filename_into_apple_type_and_number(paths[0].name)
    apple_ids = [first_apple_id]
    for path in paths[1:]:
        _, apple_id = _split_filename_into_apple_type_and_number(path.name)
        apple_ids.append(apple_id)
        mesh_parts = read_obj(path)
        vertices, faces = mesh_parts[0], mesh_parts[4]
        if len(vertices) != len(template_mesh_parts[0]) or not np.array_equal(faces, template_mesh_parts[4]):
            raise ValueError(
                f"Mesh {path} does not have the same vertex count and face topology as {paths[0]}."
            )
        all_vertices.append(vertices)

    samples = np.stack(all_vertices).reshape(len(paths), -1)
    mean = samples.mean(axis=0)
    centered = samples - mean
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    eigenvalues = singular_values**2 / (len(paths) - 1)

    if len(eigenvalues) and eigenvalues[0] > 0:
        tolerance = np.finfo(np.float64).eps * max(centered.shape) * eigenvalues[0]
        keep = eigenvalues > tolerance
        eigenvalues = eigenvalues[keep]
        components = right_vectors[keep]
    else:
        eigenvalues = np.empty(0, dtype=np.float64)
        components = np.empty((0, samples.shape[1]), dtype=np.float64)

    pca = ShapePCA(
        mean=mean,
        components=components,
        explained_variance=eigenvalues,
        weights=centered @ components.T,
        apple_name=apple_name,
        apple_ids=apple_ids,
        mesh_name=mesh_name,
        template_name=paths[0].name,
    )
    _save_shape_pca(pca, output_path)
    return pca


def _load_shape_pca(model: ShapePCA | str | Path) -> ShapePCA:
    if isinstance(model, ShapePCA):
        pca = model
    else:
        with np.load(Path(model), allow_pickle=False) as archive:
            pca = ShapePCA(
                mean=np.array(archive["mean"], dtype=np.float64),
                components=np.array(archive["components"], dtype=np.float64),
                explained_variance=np.array(archive["explained_variance"], dtype=np.float64),
                weights=np.array(archive["weights"], dtype=np.float64),
                apple_ids=np.array(archive["apple_ids"], dtype=np.int_),
                apple_name=str(archive["apple_name"].item()),
                mesh_name=str(archive["mesh_name"].item()),
                template_name=str(archive["template_name"].item()),
            )

    dimension = pca.mean.size
    if pca.mean.ndim != 1 or dimension == 0 or dimension % 3:
        raise ValueError("The PCA mean must contain a non-empty sequence of XYZ vertex positions.")
    if pca.components.ndim != 2 or pca.components.shape[1] != dimension:
        raise ValueError("PCA components do not match the mean shape.")
    if pca.explained_variance.shape != (len(pca.components),):
        raise ValueError("PCA explained variance does not match the component count.")
    if pca.weights.ndim != 2 or pca.weights.shape[1] != len(pca.components):
        raise ValueError("PCA sample weights do not match the component count.")
    if len(pca.weights) == 0:
        raise ValueError("The PCA model must contain at least one sample's weights.")
    if not all(
        np.isfinite(array).all()
        for array in (pca.mean, pca.components, pca.explained_variance, pca.weights)
    ):
        raise ValueError("PCA data must contain only finite values.")
    if np.any(pca.explained_variance < 0):
        raise ValueError("PCA explained variance cannot be negative.")
    if not pca.template_name:
        raise ValueError("The PCA model is missing its OBJ template.")
    if not pca.mesh_name:
        raise ValueError("The PCA model is missing its mesh name.")
    return pca


def generate_random_variations(
        input_path_template: str | Path,
        input_path_texture: str | Path,
        input_path_texture_base: str | Path,
        pca_components: ShapePCA | str | Path,
        num_variations: int,
        output_dir: str | Path,
        seed: int | None = None,
) -> list[Path]:
    """Write random OBJ meshes near samples from a saved shape PCA model.

    Perturb each selected sample's saved weights with normal noise scaled by
    each component's standard deviation.
    """
    if isinstance(num_variations, bool) or not isinstance(num_variations, int) or num_variations < 0:
        raise ValueError("The number of variations must be a non-negative integer.")
    pca = _load_shape_pca(pca_components)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("The random seed must be an integer.")

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    width = max(4, len(str(num_variations)))
    if len(pca.apple_ids) == 0:
        raise ValueError("The PCA model must contain at least one apple ID for texture selection.")

    template_parts = read_obj(input_path_template)
    vertex_loc, vertex_uv, vert_uv_ids, vertex_normals, face_triangles, face_uv_triangles, face_norm_ids, mtllibs = template_parts    

    rng = np.random.default_rng(seed)
    original_id_indx = [int(rng.integers(len(pca.weights))) for _ in range(num_variations)]
    original_id = pca.apple_ids[original_id_indx]
    texture_ids = [int(rng.integers(len(pca.apple_ids))) for _ in range(num_variations)]
    texture_ids = pca.apple_ids[texture_ids]
    generated = [
        _keep_similar_to_original(pca, which=original_id_indx[i], rng=rng)
        for i in range(num_variations)
    ]

    output_paths = [
        directory / f"{pca.apple_name}_var_{original_id[index-1]:0{width}d}_{texture_ids[index-1]:0{width}d}.obj"
        for index in range(1, num_variations + 1)
    ]
    temp_path = output_paths[0].with_name("temp.obj")
    for output_path, flat_vertices, orig_id, texture_id in zip(output_paths, generated, original_id, texture_ids):
        # Set the vertex locs to be the generated ones and grab one of the textures at random
        texture_name = output_path.stem + ".jpg"
        write_obj(output_path=temp_path,
                  vertex_locs=flat_vertices.reshape(-1, 3),
                  uv_verts=vertex_uv,
                  vertex_normals=vertex_normals,
                  triangles=face_triangles,
                  uv_triangles=face_uv_triangles,
                  face_norm_triangles=face_norm_ids,
                  texture_name=texture_name,
                  material_name=output_path.with_suffix(".mtl").name
                  )
        write_material_file(material_path=output_path.with_suffix(".mtl"),
                            texture_filename=texture_name,
                            b_use_color_kd=False)
        _run_meshlab_filter_script(temp_path, temp_path, Path("./MeshLabScripts/post_variations.mlx"))

        mesh_parts = read_obj(temp_path)
        vertex_loc, vertex_uv, vert_uv_ids, vertex_normals, face_triangles, face_uv_triangles, face_norm_ids, mtllibs = mesh_parts
        write_obj(output_path=output_path,
                  vertex_locs=vertex_loc,
                  uv_verts=vertex_uv,
                  vertex_normals=vertex_normals,
                  triangles=face_triangles,
                  uv_triangles=face_uv_triangles,
                  face_norm_triangles=face_norm_ids,
                  texture_name=texture_name,
                  material_name=output_path.with_suffix(".mtl").name
                  )

        # Generate a random texture
        input_texture_name = f"{pca.apple_name}_{texture_id:03d}_{pca.mesh_name}.jpg"
        texture_source = Path(input_path_texture).with_name(input_texture_name)
        texture_destination = output_path.with_name(texture_name)
        create_variation(input_path=texture_source,
                         output_path=texture_destination,
                         image_size_start=128,
                         image_size_final=2048,
                         noise_pos=0.5,
                         noise_color=0.25,
                         noise_detail=0.1,
                         b_write_debug_images=False)
    return output_paths


def main() -> None:
    from filename_fixing import ROOT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    root_dir = ROOT_DIR
    analyze = commands.add_parser("analyze", help="Compute and save PCA shape parameters.")
    analyze.add_argument("--mesh-directory", nargs="?", default="AlignedMeshes", type=str)
    analyze.add_argument("--root-dir", nargs="?", default=root_dir, type=str)
    analyze.add_argument("--output_name", nargs="?", default="./DataCanonical/model.npz", type=str)

    generate = commands.add_parser("generate", help="Generate random OBJ variations.")
    generate.add_argument("--root-dir", nargs="?", default=root_dir, type=str)
    generate.add_argument("--pca-file", nargs="?", default="./DataCanonical/Envy_model.npz", type=Path)
    generate.add_argument("--count", nargs="?", default=15, type=int)
    generate.add_argument("--output-dir", nargs="?", default="Variations", type=Path)
    generate.add_argument("--texture-dir", nargs="?", default="PaddedTexture", type=Path)
    generate.add_argument("--seed", type=int, help="Seed for repeatable random variations.")

    args = parser.parse_args()
    if args.command == "analyze":
        mesh_path = Path(args.root_dir) / args.mesh_directory
        output_dir = Path(args.output_name)
        pca = compute_shape_variation(
            mesh_path, output_dir
        )
        print(
            f"Saved PCA for {len(pca.apple_ids)} meshes with "
            f"{len(pca.components)} components to {output_dir}."
        )
    else:
        pca_file = Path(args.pca_file)
        paths = generate_random_variations(input_path_template=Path(args.root_dir).parent / "Canonical" / "apple_fullres.obj",
                                           input_path_texture=Path(args.root_dir) / args.texture_dir / "FullRes.jpg",
                                           input_path_texture_base= Path(args.root_dir) / "TextureBase",
                                           pca_components=pca_file,
                                           num_variations=args.count,
                                           output_dir=Path(args.root_dir) / args.output_dir,
                                           seed=args.seed
        )
        print(f"Wrote {len(paths)} shape variations to {Path(args.root_dir) / args.output_dir}.")


if __name__ == "__main__":
    main()
