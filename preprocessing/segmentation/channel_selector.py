#!/usr/bin/env python3
"""
Channel selection preview for Cellpose segmentation.

Overlays masks on both left and right channels to help determine which channel
to use for segmentation. Displays side-by-side comparisons of:
1. Left channel with segmentation overlay
2. Right channel with segmentation overlay

This helps identify which channel provides better cell visibility and segmentation quality.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import warnings

warnings.filterwarnings("ignore")
import tifffile as tiff
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from utils import setup_plot_style
setup_plot_style('paper')
import matplotlib.patches as patches
import scipy.io as sio
import h5py


class ChannelSelector:
    """Preview tool for selecting optimal segmentation channel."""
    
    def __init__(self, pixel_size_nm: float = 117.0):
        """
        Initialize channel selector.
        
        Parameters:
        -----------
        pixel_size_nm : float
            Pixel size in nanometers (for reference)
        """
        self.pixel_size_nm = pixel_size_nm
    
    def diagnose_axes(self, image: np.ndarray, mask: np.ndarray) -> dict:
        """
        Diagnose potential axis misalignments between image and mask.
        
        Tests different interpretations and returns diagnostics.
        
        Parameters:
        -----------
        image : np.ndarray
            Input image
        mask : np.ndarray
            Segmentation mask
            
        Returns:
        --------
        dict : Diagnostics including axis info and alignment checks
        """
        # Extract 2D from image if needed
        if image.ndim == 3:
            if image.shape[0] < image.shape[1]:
                img_2d = image[0]
            else:
                img_2d = image
        else:
            img_2d = image
        
        diag = {
            'image_shape': img_2d.shape if img_2d.ndim >= 2 else image.shape,
            'mask_shape': mask.shape,
            'shape_match': img_2d.shape == mask.shape if img_2d.ndim >= 2 else False,
            'shape_match_transposed': np.transpose(img_2d).shape == mask.shape if img_2d.ndim >= 2 else False,
            'aspect_ratio': img_2d.shape[1] / img_2d.shape[0] if img_2d.ndim >= 2 else None,
            'mask_aspect_ratio': mask.shape[1] / mask.shape[0],
        }
        
        print("\n=== AXIS DIAGNOSIS ===")
        print(f"Image 2D shape: {diag['image_shape']} (rows×cols = Y×X)")
        print(f"Mask shape:    {diag['mask_shape']} (rows×cols = Y×X)")
        print(f"Shapes match directly: {diag['shape_match']}")
        print(f"Shapes match after transpose: {diag['shape_match_transposed']}")
        print(f"Image aspect ratio (cols/rows): {diag['aspect_ratio']:.2f}")
        print(f"Mask aspect ratio (cols/rows): {diag['mask_aspect_ratio']:.2f}")
        
        # Check if aspect ratios are inverted
        if abs(diag['aspect_ratio'] - 1/diag['mask_aspect_ratio']) < 0.01:
            print("⚠️  ASPECT RATIOS ARE INVERTED - possible X/Y axis swap needed")
            diag['axes_potentially_swapped'] = True
        else:
            diag['axes_potentially_swapped'] = False
        
        return diag
    
    def load_roiset_masks(self, roiset_folder: Path, target_shape: Optional[Tuple[int, int]] = None, transpose_masks: bool = True) -> np.ndarray:
        """
        Load all binary masks from a ROISet folder and combine into instance segmentation.
        
        Each MAT file contains one cell's binary mask. This method loads all masks
        and combines them into a single instance segmentation (cell_id at each pixel).
        
        Parameters:
        -----------
        roiset_folder : Path
            Path to ROISet folder containing MAT files
        target_shape : Tuple[int, int], optional
            Target shape to resize masks to. If None, uses first mask's shape.
        transpose_masks : bool, default=True
            Whether to transpose masks from MATLAB format (MATLAB uses column-major, Python uses row-major)
            
        Returns:
        --------
        np.ndarray : Instance segmentation mask (0=background, 1=cell1, 2=cell2, etc.)
        """
        roiset_folder = Path(roiset_folder)
        mat_files = sorted(roiset_folder.glob("*.mat"))
        
        if not mat_files:
            print(f"Warning: No MAT files found in {roiset_folder}")
            return np.zeros((512, 512), dtype=np.uint16)
        
        print(f"Loading {len(mat_files)} masks from {roiset_folder.name}")
        
        instance_mask = None
        
        for cell_id, mat_file in enumerate(mat_files, start=1):
            try:
                binary_mask = None
                mask_shape_original = None
                
                # Try HDF5 format first (MATLAB v7.3+)
                if h5py is not None:
                    try:
                        with h5py.File(str(mat_file), 'r') as f:
                            # List available datasets
                            datasets = list(f.keys())
                            print(f"  Cell {cell_id}: HDF5 datasets in {mat_file.name}: {datasets}")
                            
                            # Try common variable names
                            for var_name in ['bw', 'bw_1', 'BW', 'mask', 'segmentation', 'roi_mask', 'rme']:
                                if var_name in f:
                                    data = np.array(f[var_name], dtype=bool)
                                    mask_shape_original = data.shape
                                    print(f"    Found '{var_name}' - original shape: {mask_shape_original}, dtype: bool")
                                    
                                    # Handle MATLAB axis convention (may need to transpose)
                                    if data.ndim == 2:
                                        binary_mask = data
                                        print(f"    Using as-is (2D): {binary_mask.shape}")
                                    elif data.ndim == 3:
                                        # Could be (Z, Y, X) from MATLAB - take first Z slice
                                        binary_mask = data[0]
                                        print(f"    Taking first slice of 3D data: {binary_mask.shape}")
                                    else:
                                        binary_mask = data.squeeze()
                                        print(f"    Squeezed to: {binary_mask.shape}")
                                    break
                            
                            # If still not found, take the first numeric array
                            if binary_mask is None:
                                for key in datasets:
                                    if not key.startswith('__'):
                                        data = np.array(f[key])
                                        mask_shape_original = data.shape
                                        print(f"    Using first dataset '{key}' - shape: {mask_shape_original}, dtype: {data.dtype}")
                                        
                                        # Handle different dimensions
                                        if data.ndim == 2:
                                            binary_mask = data.astype(bool)
                                        elif data.ndim == 3:
                                            binary_mask = data[0].astype(bool)
                                            print(f"    Extracted first slice")
                                        else:
                                            binary_mask = data.squeeze().astype(bool)
                                            print(f"    Squeezed to: {binary_mask.shape}")
                                        break
                    except Exception as hdf_error:
                        print(f"    HDF5 reading failed: {hdf_error}")
                
                # Fallback to scipy for older MAT format
                if binary_mask is None and sio is not None:
                    try:
                        mat_data = sio.loadmat(str(mat_file))
                        for var_name in ['bw', 'bw_1', 'BW', 'mask', 'segmentation', 'roi_mask', 'rme']:
                            if var_name in mat_data:
                                data = mat_data[var_name]
                                mask_shape_original = data.shape
                                binary_mask = data.astype(bool)
                                print(f"    Found '{var_name}' via scipy - shape: {mask_shape_original}")
                                break
                    except Exception as scipy_error:
                        print(f"    scipy reading failed: {scipy_error}")
                
                if binary_mask is None:
                    print(f"  Cell {cell_id}: Could not find binary mask in {mat_file.name}, skipping")
                    continue
                
                # Ensure 2D
                if binary_mask.ndim > 2:
                    print(f"    Warning: Mask is {binary_mask.ndim}D, taking first slice")
                    binary_mask = binary_mask[0]
                
                print(f"    After squeeze: {binary_mask.shape}")
                
                # Transpose if needed (MATLAB convention fix)
                if transpose_masks:
                    binary_mask = binary_mask.T
                    print(f"    After transpose: {binary_mask.shape} (MATLAB→Python axis convention)")
                
                # Initialize instance mask on first valid mask
                if instance_mask is None:
                    if target_shape:
                        instance_mask = np.zeros(target_shape, dtype=np.uint16)
                        print(f"    Initializing instance mask to target: {target_shape}")
                    else:
                        instance_mask = np.zeros(binary_mask.shape, dtype=np.uint16)
                        print(f"    Initializing instance mask to mask shape: {binary_mask.shape}")
                
                # Resize if needed
                if binary_mask.shape != instance_mask.shape:
                    print(f"    Shape mismatch: mask {binary_mask.shape} != instance {instance_mask.shape}")
                    from scipy.ndimage import zoom
                    zoom_factors = (instance_mask.shape[0] / binary_mask.shape[0], 
                                  instance_mask.shape[1] / binary_mask.shape[1])
                    print(f"    Zoom factors: {zoom_factors}")
                    binary_mask = zoom(binary_mask.astype(float), zoom_factors, order=0).astype(bool)
                    print(f"    Resized to: {binary_mask.shape}")
                
                # Add to instance mask
                n_pixels = np.sum(binary_mask)
                instance_mask[binary_mask] = cell_id
                print(f"  Cell {cell_id}: Added {n_pixels} pixels to instance mask")
                
            except Exception as e:
                print(f"  Cell {cell_id}: Unexpected error loading {mat_file.name}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if instance_mask is None:
            print(f"Error: Could not load any masks from {roiset_folder}")
            return np.zeros(target_shape or (512, 512), dtype=np.uint16)
        
        unique_cells = np.unique(instance_mask)
        n_cells = len(unique_cells) - 1  # Exclude background (0)
        print(f"Successfully loaded {n_cells} cells from {roiset_folder.name}")
        print(f"Final instance mask shape: {instance_mask.shape}, unique values: {unique_cells}\n")
        return instance_mask
    def extract_channels(self, image: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract left and right channels from a side-by-side image.
        
        Detects if image has 2:1 aspect ratio (indicating two channels) and splits accordingly.
        
        Parameters:
        -----------
        image : np.ndarray
            Input image (may be 2D or higher dimensional)
            
        Returns:
        --------
        Tuple[np.ndarray, np.ndarray] : (left_channel, right_channel)
            Returns (image, None) if no 2:1 aspect ratio detected
        """
        # Extract 2D if needed
        if image.ndim > 2:
            if image.ndim == 3:
                # Find two largest dimensions (spatial dims)
                shape_sorted = sorted(enumerate(image.shape), key=lambda x: x[1], reverse=True)
                spatial_dims = sorted([shape_sorted[0][0], shape_sorted[1][0]])
                
                if spatial_dims == [1, 2]:
                    img_2d = image[0, :, :]
                elif spatial_dims == [0, 1]:
                    img_2d = image[:, :, 0]
                else:
                    img_2d = image[0]
            else:
                img_2d = image[0, 0]
        else:
            img_2d = image.copy()
        
        h, w = img_2d.shape[:2]
        aspect_ratio = max(h, w) / min(h, w)
        
        print(f"Image shape: {h} × {w}, aspect ratio: {aspect_ratio:.2f}")
        
        # Check for 2:1 aspect ratio (side-by-side channels)
        if 1.9 <= aspect_ratio <= 2.1:
            if w > h:
                # Wide image: split horizontally
                mid = w // 2
                left = img_2d[:, :mid]
                right = img_2d[:, mid:]
                print(f"Detected side-by-side channels (horizontal split)")
            else:
                # Tall image: split vertically
                mid = h // 2
                left = img_2d[:mid, :]
                right = img_2d[mid:, :]
                print(f"Detected side-by-side channels (vertical split)")
            
            return left, right
        else:
            print(f"No 2:1 aspect ratio detected - single channel image")
            return img_2d, None
    def colorize_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Create a colored version of instance segmentation mask.
        
        Each cell gets a unique color for visualization.
        
        Parameters:
        -----------
        mask : np.ndarray
            Instance segmentation mask (cell_id at each pixel)
            
        Returns:
        --------
        np.ndarray : RGB image with colored cells
        """
        num_cells = int(np.max(mask))
        h, w = mask.shape
        
        # Create colored mask using HSV color space
        rgb_mask = np.zeros((h, w, 3), dtype=np.uint8)
        
        if num_cells == 0:
            return rgb_mask
        
        # Generate colors for each cell
        for cell_id in range(1, num_cells + 1):
            # Generate color based on cell ID (cycles through hue)
            hue = (cell_id % max(num_cells, 1)) / max(num_cells, 1)
            
            # Convert HSV to RGB (simple approximation without scipy)
            # Create a more vibrant color palette
            r = int(255 * (0.5 + 0.5 * np.cos(2 * np.pi * hue)))
            g = int(255 * (0.5 + 0.5 * np.cos(2 * np.pi * (hue + 1/3))))
            b = int(255 * (0.5 + 0.5 * np.cos(2 * np.pi * (hue + 2/3))))
            
            # Set pixels for this cell
            cell_mask = mask == cell_id
            rgb_mask[cell_mask, 0] = r
            rgb_mask[cell_mask, 1] = g
            rgb_mask[cell_mask, 2] = b
        
        return rgb_mask
    
    def overlay_mask_on_image(self, 
                             image: np.ndarray, 
                             mask: np.ndarray, 
                             alpha: float = 0.3) -> np.ndarray:
        """
        Overlay a colored segmentation mask on an image.
        
        Parameters:
        -----------
        image : np.ndarray
            Grayscale or RGB image
        mask : np.ndarray
            Instance segmentation mask
        alpha : float
            Blending factor (0=image only, 1=mask only)
            
        Returns:
        --------
        np.ndarray : Overlayed RGB image
        """
        # Ensure mask matches image dimensions
        if image.shape[:2] != mask.shape[:2]:
            print(f"Warning: Image shape {image.shape[:2]} != mask shape {mask.shape[:2]}, resizing mask")
            from scipy.ndimage import zoom
            zoom_factors = (image.shape[0] / mask.shape[0], image.shape[1] / mask.shape[1])
            mask = zoom(mask.astype(float), zoom_factors, order=0).astype(mask.dtype)
        
        # Normalize image to 0-255
        if image.dtype != np.uint8:
            img_norm = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)
        else:
            img_norm = image
        
        # Convert grayscale to RGB if needed
        if image.ndim == 2:
            img_rgb = np.stack([img_norm] * 3, axis=2)
        else:
            img_rgb = image
        
        # Colorize mask
        colored_mask = self.colorize_mask(mask)
        
        # Blend
        blended = (img_rgb * (1 - alpha) + colored_mask * alpha).astype(np.uint8)
        
        return blended
    
    def create_channel_comparison(self, 
                                 image: np.ndarray, 
                                 mask: np.ndarray,
                                 image_name: str = "image") -> np.ndarray:
        """
        Create a side-by-side comparison of left and right channels with overlay.
        
        Returns a composite image with:
        - Top left: Left channel with mask overlay
        - Top right: Right channel with mask overlay
        - Bottom: Full image for reference
        
        Parameters:
        -----------
        image : np.ndarray
            Input image (may have side-by-side channels)
        mask : np.ndarray
            Instance segmentation mask
        image_name : str
            Name of image (for labeling)
            
        Returns:
        --------
        np.ndarray : Composite comparison image (RGB)
        """
        # Extract channels
        left_ch, right_ch = self.extract_channels(image)
        
        # If no dual channels, just return single comparison
        if right_ch is None:
            overlay = self.overlay_mask_on_image(left_ch, mask, alpha=0.3)
            return overlay
        
        # Normalize channels to 0-255
        def normalize_to_uint8(img):
            if img.dtype != np.uint8:
                return ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
            return img
        
        left_uint8 = normalize_to_uint8(left_ch)
        right_uint8 = normalize_to_uint8(right_ch)
        
        # Create overlays
        left_overlay = self.overlay_mask_on_image(left_uint8, mask, alpha=0.3)
        right_overlay = self.overlay_mask_on_image(right_uint8, mask, alpha=0.3)
        
        # Get sizes
        h, w = left_overlay.shape[:2]
        
        # Create composite image
        composite = np.zeros((h * 2 + 20, w * 2 + 20, 3), dtype=np.uint8)
        composite[:] = 255  # White background
        
        # Place images
        composite[0:h, 0:w] = left_overlay
        composite[0:h, w+20:w*2+20] = right_overlay
        composite[h+20:h*2+20, 0:w] = left_uint8[:, :, np.newaxis] if left_uint8.ndim == 2 else left_uint8
        composite[h+20:h*2+20, w+20:w*2+20] = right_uint8[:, :, np.newaxis] if right_uint8.ndim == 2 else right_uint8
        
        return composite
    
    def preview_multiple_images(self, 
                               image_paths: list,
                               mask_paths: list,
                               output_folder: Optional[Path] = None):
        """
        Preview channel selection for multiple images.
        
        Parameters:
        -----------
        image_paths : list
            List of image file paths
        mask_paths : list
            List of mask file paths
        output_folder : Path, optional
            Where to save preview images (if provided)
        """
        if tiff is None:
            print("ERROR: tifffile not installed")
            return
        
        if Image is None:
            print("ERROR: Pillow not installed")
            return
        
        if output_folder:
            output_folder = Path(output_folder)
            output_folder.mkdir(parents=True, exist_ok=True)
        
        print(f"\nCreating channel selection previews for {len(image_paths)} images...")
        print("(Not saving outputs as per user request)\n")
        
        for img_path, mask_path in zip(image_paths, mask_paths):
            img_path = Path(img_path)
            mask_path = Path(mask_path)
            
            print(f"Processing: {img_path.name}")
            
            try:
                # Load image and mask
                image = tiff.imread(str(img_path))
                mask = tiff.imread(str(mask_path))
                
                # Extract 2D mask if needed
                if mask.ndim == 3:
                    mask = mask[0]
                while mask.ndim > 2:
                    mask = mask[0]
                
                # Create comparison
                comparison = self.create_channel_comparison(image, mask, img_path.stem)
                
                # Count cells
                n_cells = len(np.unique(mask)) - 1
                print(f"  Cells detected: {n_cells}")
                
                # Optionally save (currently disabled)
                # if output_folder:
                #     output_path = output_folder / f"{img_path.stem}_channel_comparison.png"
                #     Image.fromarray(comparison).save(str(output_path))
                #     print(f"  Saved: {output_path.name}")
                
            except Exception as e:
                print(f"  ERROR: {e}")
        
        print("\nChannel selection preview complete!")


def create_channel_preview(image_path: Path, 
                          mask_path: Path,
                          output_path: Optional[Path] = None) -> np.ndarray:
    """
    Quick function to create channel preview for a single image.
    
    Parameters:
    -----------
    image_path : Path
        Path to image
    mask_path : Path
        Path to segmentation mask
    output_path : Path, optional
        Where to save the preview (if provided)
        
    Returns:
    --------
    np.ndarray : Comparison image
    """
    if tiff is None:
        raise ImportError("tifffile required")
    
    selector = ChannelSelector()
    
    # Load
    image = tiff.imread(str(image_path))
    mask = tiff.imread(str(mask_path))
    
    # Ensure 2D mask
    if mask.ndim > 2:
        mask = mask[0]
    
    # Create comparison
    comparison = selector.create_channel_comparison(image, mask, image_path.stem)
    
    return comparison


if __name__ == "__main__":
    # Example: Preview channel selection with actual ROISet masks
    import re
    
    # Enable inline matplotlib display
    if plt is not None:
        import matplotlib
        matplotlib.use('TkAgg')  # Use interactive backend
    
    selector = ChannelSelector()
    
    patient_folder = Path(r"D:\Leukemia FL Images\Patient 5A")
    
    # Get all TIFF images
    image_paths = sorted(patient_folder.glob("*_channels_*.tif"))[:3]  # First 3 images
    
    print(f"Found {len(image_paths)} images in {patient_folder}\n")
    
    # Only run if paths exist
    if patient_folder.exists() and len(image_paths) > 0:
        for idx, img_path in enumerate(image_paths):
            # Match image to corresponding ROISet
            # Extract posXY number from filename
            match = re.search(r'posXY(\d+)', img_path.name)
            if not match:
                print(f"Could not extract posXY number from {img_path.name}")
                continue
            
            pos_num = int(match.group(1))
            roiset_num = pos_num + 1  # posXY0 -> ROISet_1
            roiset_folder = patient_folder / f"ROISet_{roiset_num}"
            
            if not roiset_folder.exists():
                print(f"ROISet folder not found: {roiset_folder}")
                continue
            
            print(f"\n{'='*60}")
            print(f"Image {idx+1}: {img_path.name}")
            print(f"ROISet: {roiset_folder.name}")
            print(f"{'='*60}")
            
            try:
                # Load image
                image = tiff.imread(str(img_path))
                print(f"Image shape: {image.shape}, dtype: {image.dtype}")
                
                # Analyze image structure
                if image.ndim == 3:
                    if image.shape[0] < image.shape[1]:
                        print(f"  → First dimension is small ({image.shape[0]}): likely 'Z' or 'channel' (may need to extract)")
                    if image.shape[2] > image.shape[1]:
                        print(f"  → Last dimension is largest ({image.shape[2]}): likely 'width' (could be 2 side-by-side channels)")
                        aspect = image.shape[2] / image.shape[1]
                        print(f"  → Width/Height ratio: {aspect:.2f}")
                    print(f"  → Interpretation: shape[0]={image.shape[0]} (Z/channel), shape[1]={image.shape[1]} (rows/Y), shape[2]={image.shape[2]} (cols/X)")
                
                # Load masks from ROISet
                mask = selector.load_roiset_masks(roiset_folder, target_shape=None, transpose_masks=True)
                print(f"Mask shape: {mask.shape}, dtype: {mask.dtype}")
                print(f"  → Mask interpretation: shape[0]={mask.shape[0]} (rows/Y), shape[1]={mask.shape[1]} (cols/X)")
                print(f"Unique cell IDs: {np.unique(mask)}, Total cells: {len(np.unique(mask))-1}")
                
                # Diagnose axis alignment
                diag = selector.diagnose_axes(image, mask)
                
                # Create comparison
                print(f"\nCreating channel comparison...")
                comparison = selector.create_channel_comparison(image, mask, img_path.stem)
                print(f"Comparison shape: {comparison.shape}")
                
                # Display inline
                if plt is not None:
                    fig, ax = plt.subplots(figsize=(12, 6))
                    ax.imshow(comparison)
                    ax.set_title(f"{img_path.name} - Channel Comparison")
                    ax.axis('off')
                    plt.tight_layout()
                    plt.show()
                    print("Image displayed")
                else:
                    print("matplotlib not available for display")
                
            except Exception as e:
                print(f"ERROR processing {img_path.name}: {e}")
                import traceback
                traceback.print_exc()
    else:
        print(f"Dataset not found at {patient_folder}")
