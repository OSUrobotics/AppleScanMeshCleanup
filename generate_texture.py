""" More texture
The following code produces a texture generation function that produces textures similar to the ones
in the NormalizedTexture directory. The texture consists of a base color (mostly red with shifts to yellow)

Efros-Leung quilting algorithm is used to generate the texture by sampling and stitching patches from the base texture.
hugging face
Neural Texture Synthesis / Gatys Gram Matrix 
through a pre-trained VGG19 convolutional network in PyTorch to extract feature maps, compute their Gram matrices (which capture texture statistics regardless of spatial layout),

1. Layered Anatomy: Apple skin breaks down into three distinct, easily synthesized layers:
	• Base Color Gradient: Smooth transitions between blush red, golden yellow, and green-yellow near the stem/calyx, driven by low-frequency noise and your 30 examples' color palettes.
	• Vertical Striations (Streaks): High-frequency directional noise stretched vertically from stem to calyx.
	• Lenticels (Speckles) & Blemishes: Fine, scattered pale dots (lenticels) and subtle dark organic flecks extracted or modeled from your 30 samples.

    Combine the layers in NumPy / OpenCV:
1. Base & Blush Layer: Blend a yellow/green base with a red blush mask modulated by low-frequency 3D Simplex noise.
2. Directional Streaks: Stretch 3D noise heavily along the height axis (e.g., frequency = (18.0, 18.0, 1.5)) to create the characteristic vertical apple striping.
3. Lenticels (Light Speckles): Threshold high-frequency cellular/Worley or white noise, blur slightly, and screen-blend pale yellow/tan dots onto the skin.

• Data-Driven Color Palettes: Write a quick helper script to extract the dominant base yellow/green and red blush RGB colors from each of your 30 images so each generated apple picks a real color pair from your dataset.
• Detail Transfer (High-Pass Overlay): Instead of synthesizing speckles from scratch, you can apply a high-pass filter (img - cv2.GaussianBlur(img, (21, 21), 0)) to your 30 real apple textures to isolate their authentic micro-pores, wax sheen, and fine blemishes, then blend that detail layer on top of your newly generated base colors.

Because your mesh is already in a canonical spherical form, combining Trimesh (for UV/3D coordinate mapping) with PyVista or Kaolin/PyTorch3D (for baking and rendering) is the best Python stack—it
    """

