""" Going from oroginal Revo scans to consistantly parameterized, topologically spherical meshes with a cylindrical parameterization
Directories
All of these options operate on directories, taking files named appletype_index_stuff.obj from one directory, performing the
operation, and saving the results to the destination directory.
The root directory is defined here but can be overridden by the --root-dir argument.

Most of the actual code that gets called is in MeshLabCleanup.py 
The directory names are largely chosen for you, and correspond to the stages of processing described above.

   OriginalRevoScans : The original output meshes, labeled Apple_#_FullRes.obj
   MeshLabCleaned : Derived from the Revo scans by automatic filtering and downsampling
           - it is safe to overwrite these 
   BlenderStemRemoved : Manually cut out the stem 
   Voxelized : Generate a new, clean mesh using voxelization and build the cylindrical parameterization. Runs on BlenderStemRemoved
           - it is safe to overwrite these
   Parameterized : Derived from Voxelized by adding the cylindrical parameterization.
           - it is safe to overwrite these
   NormalizedTexture : Derived from Parameterized by normalizing UV charts
           - it is safe to overwrite these    
   BlenderRebaked : Bake the texture map from the NormalizedTexture and (manually) clean up the stem texture
           - it is safe to overwrite these, until you re-paint the texture manually.
   CheckTopology : Check the topology of the mesh using the seam topology.
   Final : Generate Hi and Low res meshees from BlenderTextured.
   """
import argparse
from functools import partial
import os
from pathlib import Path

from MeshLabCleanup import (
    check_topology,
    cleanup_mesh,
    downsample_mesh,
    parameterize_mesh,
    process_meshes,
    voxelize_mesh,
    _rename_mesh
)
from bake_textures import (
    DEFAULT_CAGE_EXTRUSION,
    DEFAULT_MAX_RAY_DISTANCE,
    _projection_distance,
    bake_textures,
)
from align_quadrants import align_meshes

from normalize_uv_projection import normalize_uv_projection
from pad_texture_maps import expand_texture_map

from remove_calyx import cutout_calyx_and_save
from remove_calyx_and_patch import remove_calyx_and_save
from base_color import kmeans_base_coat

from filename_fixing import ROOT_DIR, BLENDER_EXECUTABLE

# These are meshlab scripts used for various mesh processing operations.
SCRIPT_DIR = Path(__file__).resolve().parent
MLX_SCRIPTS = {
    "cleanup": SCRIPT_DIR / "MeshLabScripts" / "MeshLabCleanup.mlx",
    "downsample_lowres": SCRIPT_DIR / "MeshLabScripts" / "downsample_lowres.mlx",
    "downsample_hires": SCRIPT_DIR / "MeshLabScripts" / "downsample_hires.mlx",
    "downsample_fullres": SCRIPT_DIR / "MeshLabScripts" / "downsample_fullres.mlx",
    "voxelize": SCRIPT_DIR / "MeshLabScripts" / "post_tunnel.mlx",
}


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Clean up, downsample, voxelize, parameterize, parameterize fullres, bake textures, normalize UV textures, remove calyx, align with canonical, or compute base coat using k-means."
    )
    parser.add_argument(
        "--root-dir",
        required=False,
        default=ROOT_DIR,
        help="Path to the root directories containing the meshes to process.",
    )
    parser.add_argument(
        "--operation",
        required=True,
        # See MLX_SCRIPTS and the list of additional operations below for valid choices.
        choices=(*MLX_SCRIPTS, 
                 "parameterize", 
                 "parameterize_fullres", 
                 "normalize_uv_projection", 
                 "bake_textures", 
                 "align_meshes", 
                 "downsample", 
                 "cutout_calyx", 
                 "remove_calyx", 
                 "check_topology", 
                 "pad_texture_map", 
                 "rename", 
                 "base_coat_kmeans"),
        help="Operation to run; selects the input/output directories.",
    )
    # This is only used for a few debugging operations, like rename or check_topology, that do not have dedicated input/output directories.
    parser.add_argument(
        "--source-dir",
        required=False,
        help="One of the subdirectories: eg OriginalRevoScans, MeshLabCleaned, MeshLabDownsampled, and BlenderTextures.",
    )
    # Same here
    parser.add_argument(
        "--dest-dir",
        required=False,
        help="One of the subdirectories: eg MeshLabCleaned, MeshLabDownsampled, BlenderStemRemoved, Voxelized, BlenderRebaked, NormalizedTexture, and Final.",
    )
    # Same here, but this is the tag after appletype_#_ in the filename
    parser.add_argument(
        "--dest-name",
        required=False,
        help="What to append after Apple# for the file name.",
    )
    # You can use this to force overwriting, but it's a lot cleaner just to delete the files you want replace
    parser.add_argument(
        "--replace-existing",
        required=False,
        action="store_true",
        help="Overwrite existing files if they exist.",
    )
    # Also used for controlling overwriting behavior, but with a prompt for older files.
    parser.add_argument(
        "--prompt-overwrite-older",
        required=False,
        action="store_true",
        help="List outputs older than their matching inputs and prompt before overwriting.",
    )
    # Path to the Blender executable for bake_textures option.
    parser.add_argument(
        "--blender",
        required=False,
        default=BLENDER_EXECUTABLE,
        help="Path to the Blender executable for bake_textures option.",
    )
    # Blender bake arguments - this uses Blender's smart_uv texture mapping, which is ok but not great
    parser.add_argument(
        "--use_smart_uv",
        required=False,
        action="store_true",
        help="Use Blender's smart uv projection to override existing uv texture coordinates for bake_textures option.",
    )
    parser.add_argument(
        "--image-size",
        required=False,
        type=int,
        default=2048,
        help="Image size for the baked textures (default: 2048).",
    )
    # Increase this and the max-ray-distance if you are getting blank/black spots in the baked textures.
    parser.add_argument(
        "--cage-extrusion", type=_projection_distance, default=DEFAULT_CAGE_EXTRUSION,
        help="Bake cage extrusion in scene units (default: 0.25).",
    )
    # Always make sure this is bigger than the cage extrusion to avoid baking artifacts.
    parser.add_argument(
        "--max-ray-distance", type=_projection_distance, default=DEFAULT_MAX_RAY_DISTANCE,
        help="Maximum bake ray distance in scene units (default: 0.35; 0 means unlimited).",
    )
    # There are three resolutions of the canonical, usually use fullres
    parser.add_argument(
        "--canonical", type=str, default="fullres",
        help="Canonical mesh to align to (default: fullres).",
    )
    # This controls how accurate the reconstructed base texture is, with more centers leading to finer detail but increased computation time.
    parser.add_argument(
        "--ncenters", type=int, default=30,
        help="Number of centers for k-means clustering (default: 30).",
    )
    parser.add_argument(
        "--variation-shape", type=float, default=0.5,
        help="Percentage of SD noise to add when generating shape variations (default: 0.5).",
    )
    parser.add_argument(
        "--variation-color-centers", type=float, default=0.5,
        help="Percentage of SD noise to add when generating random texture detail (default: 0.5).",
    )
    parser.add_argument(
        "--variation-colors", type=float, default=0.5,
        help="Percentage of SD noise to add to colors when generating random texture detail (default: 0.5).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root_dir = Path(args.root_dir)

    replace_existing = args.replace_existing
    if args.operation == "cleanup":
        # Takes the original scans from Revo and runs 
        #.  - the MeshLabCleanup.mlx to get rid of duplicate vertices, etc, then downsample
        # Starts with apple_id_xFullResx and puts apple_id_xFullResx into the cleaned directory
        input_dir = root_dir / "OriginalRevoScans"
        output_dir = root_dir / "MeshLabCleaned"
        # You will need to manually remove the stem and place them in this directory
        stem_dir = root_dir / "BlenderStemRemoved"
        if not os.path.exists(stem_dir):
            os.makedirs(stem_dir)
        
        process_file = partial(
            cleanup_mesh,
            mlx_script_path=MLX_SCRIPTS["cleanup"],
            output_tag=args.dest_name
        )
    elif args.operation == "voxelize":
        # The meshes in MeshCleaned up are currently being hand cleaned with the stem removed and put in BlenderStemRemoved
        # They are then (optionally) re-textured automatically and placed in BlenderNoStemRebaked
        #. This step will use the non-rebaked (but no stem) as input, since the mesh is the same
        input_dir = root_dir / "BlenderStemRemoved"
        output_dir = root_dir / "Voxelized"
        process_file = partial(
            voxelize_mesh,
        )
    elif args.operation == "parameterize":
        # Take the meshes in voxelized and parameterize them with cylindrical coordinates
        input_dir = root_dir / "Voxelized"
        output_dir = root_dir / "Parameterized"
        process_file = partial(
            parameterize_mesh,
        )
    elif args.operation == "normalize_uv_projection":
        # Stretch the UV charts from parameterized out to circles and a diamond
        input_dir = root_dir / "Parameterized"
        seam_dir = root_dir / "Parameterized"
        output_dir = root_dir / "NormalizedTexture"

        process_file = partial(
            normalize_uv_projection,
            seam_path=seam_dir
        )
    elif args.operation == "bake_textures":
        # Now recolor the texture maps with the new UV parameterization
        # (Optional) if smart_uv is set will take the manually cleaned meshes in BlenderStemRemoved
        #.  and re-do the texture with Blender's smartuv
        if args.use_smart_uv:
            input_dir = root_dir / "BlenderStemRemoved"
            output_dir = root_dir / "BlenderNoStemRebaked"
        else:
            input_dir = root_dir / "NormalizedTexture" 
            output_dir = root_dir / "BlenderRebaked"

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Sometimes rebaking from the original scans leaves a lot of gaps; one option is to
        #. rebake the stem removed and then use those instead of the original scans.
        # source_dir = root_dir / "BlenderNoStemRebaked"
        source_dir = root_dir / "OriginalRevoScans"
        process_file = partial(
            bake_textures,
            source_dir=source_dir,
            use_smart_uv=args.use_smart_uv,
            blender=args.blender,
            cage_extrusion=args.cage_extrusion,
            max_ray_distance=args.max_ray_distance,
        )
    elif args.operation == "pad_texture_map":
        # Expand the texture maps by padding them to avoid artifacts at the edges
        input_dir = root_dir / "BlenderRebaked"
        output_dir = root_dir / "PaddedTexture"
        seam_path = root_dir / "NormalizedTexture"

        process_file = partial(
            expand_texture_map,
            seam_path=seam_path
        )
    elif args.operation == "cutout_calyx":
        # For downsampling to lowres, and for alignment, need meshes with the calyx removed
        input_dir = root_dir / "BlenderRebaked"
        output_dir = root_dir / "Calyx" 
        seam_path = root_dir / "NormalizedTexture"
        process_file = partial(
            cutout_calyx_and_save,
            seam_path=seam_path
        )
    elif args.operation == "remove_calyx":
        # For downsampling to lowres, and for alignment, need meshes with the calyx removed
        input_dir = root_dir / "PaddedTexture"
        output_dir = root_dir / "CalyxRemoved"
        seam_path = root_dir / "NormalizedTexture"
        process_file = partial(
            remove_calyx_and_save,
            seam_path=seam_path
        )
    elif args.operation == "downsample":
        # Do all three downsample operations: lowres, hires, and fullres
        input_dir = root_dir / "PaddedTexture"
        output_dir = root_dir / "Final"
        process_file = partial(
            downsample_mesh,
            mlx_script_paths=[
                MLX_SCRIPTS["downsample_lowres"],
                MLX_SCRIPTS["downsample_hires"],
                MLX_SCRIPTS["downsample_fullres"],
            ],
        )
    elif args.operation == "downsample_lowres":
        #
        input_dir = root_dir / "CalyxRemoved"
        output_dir = root_dir / "LowRes"
        seam_path = root_dir / "CalyxRemoved" / "foo.txt"
        process_file = partial(
            downsample_mesh,
            seam_path=seam_path,
            mlx_script_paths=[MLX_SCRIPTS["downsample_lowres"]],
        )
    elif args.operation == "downsample_hires":
        #
        input_dir = root_dir / "PaddedTexture"
        output_dir = root_dir / "HighRes"
        seam_path = root_dir / "NormalizedTexture" / "foo.txt"
        process_file = partial(
            downsample_mesh,
            seam_path=seam_path,
            mlx_script_paths=[MLX_SCRIPTS["downsample_hires"]],
        )
    elif args.operation == "downsample_fullres":
        #
        input_dir = root_dir / "PaddedTexture"
        output_dir = root_dir / "FullRes"
        seam_path = root_dir / "NormalizedTexture" / "foo.txt"
        process_file = partial(
            downsample_mesh,
            seam_path=seam_path,
            mlx_script_paths=[MLX_SCRIPTS["downsample_fullres"]],
        )
    elif args.operation == "align_meshes":
        input_dir = root_dir / "CalyxRemoved"
        output_dir = root_dir / "AlignedMeshes"

        canonical_path = root_dir.parent / "Canonical" / f"apple_{args.canonical}.obj"
        process_file = partial(
            align_meshes,
            canonical_path=canonical_path
        )
    elif args.operation == "base_coat_kmeans":
        input_dir = root_dir / "PaddedTexture"
        output_dir = root_dir / "TextureBase"

        canonical_path = Path("./DataCanonical") / f"apple_fullres.obj"
        process_file = partial(
            kmeans_base_coat,
            canonical_path=canonical_path,
            n_clusters=args.ncenters,
            image_res=128
        )
    elif args.operation == "rename":
        input_dir = root_dir / args.source_dir
        output_dir = root_dir / args.dest_dir
        if not args.source_dir or not args.dest_dir:
            raise ValueError("Both --source-dir and --dest-dir must be specified for the rename operation.")
        process_file = partial(
            _rename_mesh,
            use_original_material_file=args.use_original_material_file,
        )
    elif args.operation == "check_topology":
        if not args.source_dir:
            raise ValueError("The --source-dir must be specified for the check_topology operation.")
        input_dir = root_dir / args.source_dir
        output_dir = root_dir / "Check"
        process_file = partial(
            check_topology,
        )
        replace_existing = True
    else:
        raise ValueError(f"No valid command {args.operation}")

    processed_files = process_meshes(
        input_dir,
        output_dir,
        process_file,
        prompt_overwrite_older=args.prompt_overwrite_older,
        replace_existing_outputs=replace_existing,
        new_tag_output_filename=args.dest_name,
        input_extensions=(".obj",),
    )


if __name__ == "__main__":
    main()
