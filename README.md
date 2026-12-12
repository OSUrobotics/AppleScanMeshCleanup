# Usage and flow

This is primarily support code for cleaning up Revo-scanned meshes of apples and secondarily code for aligning all of those meshes in order to create a "more of the same" apple generator script that tries to match the specific variety's variation. 

Caveat: Most of this code is LLM generated (with a lot of guidance) and uses PyMeshLib, MeshLib, and Blender functionality. 

## Cleanup process:
This is probably useful, regardless of if you want to use the meshes to make more of the same. RevoScan produces high density, really ugly meshes, with a lot of small tunnels and non-manifold edges and semi-janky texture map (lots of small patches). If you try to downsample this to a more reasonable size (like 5,000 faces) it produces gaps in the texture maps and dense clusters of vertices around bad areas, with big polygons elsewhere. The process here cleans up the mesh and produces a texture map in three, well defined pieces. This makes fixing the texture map a lot easier and supports extensive downsampling.

## Code:
For the most part this is one python file per operation, with some shared code. It's almost all procedural, not object-based, since it's take in a file, do something with it, then produce an output. Every step in the process moves the mesh(es) from one directory to the next. It's set up to only re-do a step if the output file is either newer than the input one or it doesn't exist. Most of the files have a main file that will process one explicit file for debugging purposes. 

## Scanning:
A note on scanning: You need to leave the stem on the apple. Otherwise, RevoScan can't align the meshes (top and side scan - see instructions below). But, because you have a stem, you have to take it out again... that's why there's one manual step to remove the stem.

## Texture maps
The original revo scans are 4096 resolution, but are usually only half full. Because the new parameterization tends to fill the space, using 2048 seems sufficient. The final texture maps are padded out a bit so that if the downsampling pushes the uv coordinates outside of the circle and diamond there are no visible seams. Also need this so that if the texture maps are downsampled/resized then it doesn't blend in black.

# Mesh processing

- Scan the apples with a table-top scanner using RevoScan (or equiv)
- Step 1 use **cleanup** to downsample and clean up mesh artifacts
- (Manual - Blender) remove the stem, break any tunnels in the calyx, and mark the top (stem junction) and bottom (center of calyx) and put those locations in an applename_id.txt file
- [Optional - but can be useful to create intermediate textured meshes] Use Blender's baking function with smart uv mapping to automatically create a texture map for the cleaned up, down sampled meshes (**bake_textures** with use_smart_uv option)
- Step 2 use **voxelize** to create a clean mesh with spherical topology and a lot fewer vertices.
-- This also checks the resulting topology. It should be spherical (euler 2). If it's not, there may still be tunnels in the surface (usually the calyx). Best to go back and break them open. If there are surfaces that are too close together they will sometimes also be joined in this step
-- This creates the first version of the 'seam_topology.json' file, with the end points
- Step 3 use **parameterize** to add the stem/calyx rings and three texture seams.
-- This splits the mesh into three parts, a top cap that ends at the shoulders of the apple, a bottom cap that similarly ends at the lowest points of the apple bumpy bits at the bottom. The top caps are placed into circles in the upper and lower corners of the texture map.
-- The middle of the apple is mapped to a rectangle placed diagonally in the texture map
-- If the middle chart overlaps either the top or bottom chart, it is contracted along the cap-to-cap diagonal until it clears both the top and bottom charts, preserving triangle orientation.
-- This process creates a `_seam_topology.json` file that tracks  the Y bounds and top/bottom center points (these need to be initially selected/defined by the user). It keeps the seams and which vertices belong to each of the three parts. 
-- This produces a debugging `_seam.ply` file colored by the seams. Check that these look ok; the top and bottom vertices are marked, along with the seam (which should circle the shoulder and the calyx)
-- The patching of the stem/splitting the calyx ring produces a debugging `_patch.ply` file. It should not have any wierd holes in it
-- The bulk of the gnarly code is in **uv_texture**.
-- The stem patching and calyx ring insertion are in **patch_stem_calyx_ring.py**. Not sure this stem is really necessary (it cuts out a tiny hole for the stem and patches it with a fan of vertices, and splits the calyx along a ring). The latter makes a nicer cut out when the calyx is simplified.
- Step 4 use **normalize_uv_projection** to take the texture map created in the previous step and straighten it out into two circles and a diamond. This is also really gnarly code.
- Use **bake_textures** again (Blender's baking function w/o use-smart-uv) to re-create the texture map with the new mesh.
- Step 5 (Manual) Use Blender's texture paint (or any painting program, like Gimp) to clean up any holes in the texture and erase the stem 
- Step 6 Use **pad_textures** to pad out the textures in prep for downsampling. 
- Step 7 Use **remove_calyx** to take out the calyx mesh and replace it with a disk (needed for the lowres downsampling and aligning meshes)
- Step 8 Use **downsample**  (downsample_fullres, hires and lowres will do each of these individually) to create the cleaned up (but much smaller) mesh that should be visually identical to the original scan. This also orients the mesh along the y axis, and place the stem at the origin
-- Some padding is also applied to the texture map so if the mesh smoothing causes seam uv coordinates to go over the boundary a bit it's ok
-- The hires and lowres have downsampled images
-- The lowres mesh has the complicated calyx mesh geometry removed and replaced with a simpler, smooth surface

### Mesh sizes
- The original meshes (from RevoScan) are typically on the order of a million faces.
- The voxelized scans are typically on the order of 200,000 to 400,000 faces
- The FullRes scans (made by using meshlab to downsample the rebaked voxelized ones) are on the order of 40,000 faces
- The FullRes canonical mesh has 20,000 faces (no messy calyx geometry)
- The HiRes canonical mesh has 7,000 faces (no messy calyx geometry)
- The LowRes canonical mesh has 2,000 faces

The resolutions can be set by changing the target number of faces in the **MeshLabScripts/downsample_** files. The problem isn't really geometry, it's that the texture maps get wonky with visible seams.

## More info on running pieces of this 

Most of the operations can be run stand-alone using the main function in the corresponding file. Your mileage may vary.

There's more information on how to clean up the scans and the Blender processing here: [Instructions](https://docs.google.com/document/d/1VNYZVNQCl2NPY8_LQbEhR_85cBMGDxbPyeexvK_tSUA/edit?tab=t.0)

The launch.json file has examples of calling each of these (the --operation name is given in parenthesis above). The directories are largely made for you and you just supply the root directory. Keep all the apples of one type in one directory. Name the scans some version os AppleType#Whatever.obj when you create them and put them in a folder OriginalRevoScans. 

The code will not over-write an existing file unless replace_existing is set. 

# Generating new variants

I went very old-school with this, because there just aren't enough examples to interpolate, let alone extrapolate, variants. There's two parts to making new variants: the shape and the texture map.

- Shape: I map a 'canonical' shape to each of the meshes. Then it's a matter of running PCA on the vertex locations. Grabbing one of the original meshes, using it's PCA weights with a bit of noise gives reasonable shapes. Randomly setting PCA weights does not.

TODO: blend between two shapes instead of using just one

- Texture: I extract out a low-res color blend as a base coat, then add the original detail back in. The detail is too comples - and spatially varying - to support random texture creation.

There is a canonical mesh (**make_apple_geometry.py**) generator; the results are stored in the **DataCanonical** folder. The other files in that folder (the **uv** mapping) are made in **project_surface.py**.

## Normalization process

For the geometry, the steps are:

- Step 1, use **remove_calyx** (if not done already) to remove the gnarly geometry at the bottom of the meshes
- Step 2, use **align_meshes** to align the canonical mesh with each mesh. You can use any resolution mesh for this, but I've mostly used fullres.
- Step 3, run pca (in **shape_variation.py**, callable from the launch file) to read in all the aligned meshes. The result is stored in **applename_model.npz** in the **DataCanonical** folder

For the texture maps the pre-processing consists of creating a 'base coat' color from the texture map. This is probably could be optimized to be faster, but it's pretty slow right now. 
 - Step 1 

- Use **remove_calyx** to cut out the calyx and replace it with a grid of faces. Also saves out the calyx with it's own texture map
- UV reconstruction projects from the source OBJ onto the patched mesh, preserving the texture and rebuilding top, bottom, and side seams along target edges. It requires three connected source UV charts; seams are approximate where the meshes differ, and ambiguous seam paths are errors.
- Use **align_meshes** to align the remove calyx mesh with both the hi and low res canonical meshes
- Use **downsample_lowres** to produce a lowres mesh that has both a downsampled texture map and a flat calyx.



Alignment reads each input mesh's topology JSON from the supplied seam
directory; its calyx vertex IDs and endpoints must match the input mesh.
The canonical topology JSON is in the same
folder as the canonical OBJ; legacy seam CSV files are also accepted, but
cannot supply calyx seams and produce a warning.
The canonical body ends at -70° latitude; its bottom cap has rings down to a
calyx boundary at -85°, with spacing based on the body boundary edges. In the
bottom UV chart, the calyx ring maps to `_UV_CALYX_RADIUS` and the outer boundary
remains at `_UV_RADIUS`.
Run normalization before alignment; rebaked UV charts are not necessarily
normalized. The batch command uses `--operation align_meshes` and selects
`Canonical/apple_fullres.obj` by default (or `--canonical hires`, etc.).
The standalone command accepts `input.obj canonical.obj output.obj`.
The aligned OBJ uses the canonical UVs and material, with a JPEG texture
resampled from the input scan texture using the exported vertex-to-face
correspondences. The JPEG has the input texture's dimensions; triangle
rasterization uses bilinear sampling and adds four pixels of chart padding.
Source coordinates come from each face corner, including duplicated seam UVs.
When a correspondence creates a disproportionately stretched triangle, the
resampler warns and uses the transformed face-corner UV to locate the affected
corner on the canonical chart; it warns if a stretched triangle remains.
Degenerate mapped triangles are skipped with a warning, so distorted or
incomplete correspondences can leave gaps or overlaps in the resampled texture.
The geometry fit uses 3D coordinates only. It initially aligns and scales the
pole axes, assuming the meshes already share their rotation around that axis.
It matches the calyx rings by their 3D orientation and relative distance along
each ring, pins canonical calyx vertices to the scan ring, and maps scan calyx
vertices to canonical ring edges. Ring sampling may differ between meshes.
The top, bottom, and side seams are not matched. It divides
each mesh halfway between its extrema along its top-to-bottom pole axis, and
projects vertices onto the corresponding scan half. Scan triangles crossing
the midpoint are clipped for projection; the canonical mesh remains connected
across the boundary. The pole vertices remain pinned to the scan vertices
nearest the endpoints through four neighbor-averaging and reprojection
iterations. Other vertices use 3D surface projection for correspondence.
UV coordinates are used only afterward for texture transfer; the charts should
have the same orientation. The fit does not guarantee an intersection-free
mesh or exact vertex-to-vertex matches.


