#!/usr/bin/env python3
"""
Data loader for actual Leukemia FL Images dataset structure.

The dataset has a specific organization:
    Patient_5A/
    ├── Patient_5A_...posXY0_channels_t0_posZ0_colour1.tif   (images)
    ├── Patient_5A_...posXY1_channels_t0_posZ0_colour1.tif
    ├── ...
    ├── ROISet_1/
    │   ├── roi_1_ext.mat  (ground truth masks in MATLAB format)
    │   └── roi_2_ext.mat
    ├── ROISet_2/
    │   └── ...
    └── ...

Each image corresponds to a ROISet folder. Each MAT file in a ROISet contains
a binary mask for a single cell. Multiple masks are combined into a single
instance segmentation mask (labeled mask) where each cell gets a unique label.

This loader:
1. Loads images from the root folder
2. Loads ground truth masks from ROISet folders  
3. Matches images to ROISets (by ordinal position: image 0 -> ROISet_1, etc.)
4. Converts MATLAB masks to instance segmentation format (labeled masks)
5. Splits into 80% train / 20% validation
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import warnings
import re

warnings.filterwarnings("ignore")

try:
    import tifffile as tiff
except ImportError:
    tiff = None

try:
    import scipy.io as sio
except ImportError:
    sio = None

try:
    import h5py
except ImportError:
    h5py = None


class LeukemiaFlDataset:
    """
    Dataset loader for Leukemia FL Images with actual folder structure.
    
    Handles:
    - Loading images from root folder
    - Loading MATLAB ROI masks from ROISet subfolders
    - Creating instance segmentation masks (labeled masks)
    - Train/validation splitting (80/20)
    """
    
    def __init__(self, 
                 patient_folder: Path,
                 random_seed: int = 42):
        """
        Initialize dataset loader.
        
        Parameters:
        -----------
        patient_folder : Path
            Path to patient folder (e.g., D:\Leukemia FL Images\Patient 5A)
        random_seed : int
            Random seed for reproducible splits
        """
        self.patient_folder = Path(patient_folder)
        self.random_seed = random_seed
        
        if not self.patient_folder.exists():
            raise ValueError(f"Patient folder not found: {self.patient_folder}")
        
        print(f"Loading dataset from: {self.patient_folder}")
        
        # Find all image files in root
        self.image_files = sorted(
            list(self.patient_folder.glob("*.tif")) + 
            list(self.patient_folder.glob("*.tiff"))
        )
        
        # Filter out files in subdirectories
        self.image_files = [f for f in self.image_files if f.parent == self.patient_folder]
        
        if not self.image_files:
            raise ValueError(f"No TIFF files found in {self.patient_folder}")
        
        print(f"Found {len(self.image_files)} images")
        
        # Find all ROISet folders
        self.roiset_folders = sorted([
            d for d in self.patient_folder.glob("ROISet_*") 
            if d.is_dir()
        ])
        
        if not self.roiset_folders:
            print(f"WARNING: No ROISet folders found. Ground truth masks will not be available.")
        else:
            print(f"Found {len(self.roiset_folders)} ROISet folders")
        
        # Create image-ROISet pairs
        self.pairs = self._create_pairs()
        
        if not self.pairs:
            raise ValueError("No valid image-ROISet pairs found!")
        
        print(f"Created {len(self.pairs)} image-ROISet pairs")
        
        # Perform 80/20 split
        np.random.seed(random_seed)
        indices = np.arange(len(self.pairs))
        np.random.shuffle(indices)
        
        split_point = int(0.8 * len(self.pairs))
        self.train_indices = sorted(indices[:split_point])
        self.val_indices = sorted(indices[split_point:])
        
        print(f"Train set: {len(self.train_indices)} pairs ({len(self.train_indices)/len(self.pairs)*100:.1f}%)")
        print(f"Val set: {len(self.val_indices)} pairs ({len(self.val_indices)/len(self.pairs)*100:.1f}%)")
        
        self._stats_cache = None
    
    def _create_pairs(self) -> List[Dict]:
        """
        Create image-ROISet pairs.
        
        Strategy: Match images by posXY number extracted from filename.
        Falls back to ordinal position if parsing fails.
        
        Returns:
        --------
        List of dicts with 'image' and 'roiset' keys
        """
        pairs = []
        
        # Extract position numbers from image files
        # Filenames like: Patient_5A_5A_4nM_SNA_FLT_posXY0_channels_t0_posZ0_colour1.tif
        image_positions = {}
        for img_file in self.image_files:
            name = img_file.stem
            try:
                # Extract posXY number
                match = re.search(r'posXY(\d+)', name)
                if match:
                    pos = int(match.group(1))
                    image_positions[pos] = img_file
            except:
                pass
        
        if not image_positions:
            # Fallback: use ordinal position
            print("WARNING: Could not parse posXY from filenames. Using ordinal position.")
            for i, img_file in enumerate(self.image_files):
                image_positions[i] = img_file
        
        # Match to ROISets
        for roiset_folder in self.roiset_folders:
            # Extract ROISet number
            # Folder names like: ROISet_1, ROISet_2, etc.
            try:
                roiset_num = int(roiset_folder.name.split('_')[1])
                
                # Find corresponding image (ROISet_1 -> posXY0, ROISet_2 -> posXY1, etc.)
                img_pos = roiset_num - 1  # 0-indexed
                
                if img_pos in image_positions:
                    pairs.append({
                        'image': image_positions[img_pos],
                        'roiset': roiset_folder,
                        'name': f"ROISet_{roiset_num}",
                        'position': img_pos
                    })
            except:
                pass
        
        return pairs
    
    def load_image(self, image_path: Path) -> Optional[np.ndarray]:
        """
        Load image from TIFF file.
        
        Parameters:
        -----------
        image_path : Path
            Path to image file
            
        Returns:
        --------
        np.ndarray : Image array or None if failed
        """
        if tiff is None:
            print("ERROR: tifffile not installed. Install with: pip install tifffile")
            return None
        
        try:
            img = tiff.imread(str(image_path))
            return img
        except Exception as e:
            print(f"ERROR loading image {image_path.name}: {e}")
            return None
    
    def load_roiset_masks(self, roiset_folder: Path, transpose_masks: bool = True) -> Optional[np.ndarray]:
        """
        Load ROI masks from MATLAB files in ROISet folder.
        
        Combines all individual ROI masks into a single instance segmentation mask
        where each cell gets a unique label.
        
        Each .mat file contains one cell's binary mask. Since MATLAB uses column-major
        order and Python uses row-major, masks are transposed by default.
        
        Parameters:
        -----------
        roiset_folder : Path
            Path to ROISet folder
        transpose_masks : bool, default=True
            Whether to transpose masks from MATLAB format (fixes axis convention)
            
        Returns:
        --------
        np.ndarray : Instance segmentation mask (labeled, uint32) or None if failed
        """
        try:
            # Find all .mat files
            mat_files = sorted(roiset_folder.glob("*.mat"))
            
            if not mat_files:
                print(f"WARNING: No MAT files found in {roiset_folder.name}")
                return None
            
            # Load and combine masks
            combined_mask = None
            cell_id = 1
            
            for mat_file in mat_files:
                try:
                    mask = None
                    
                    # Try HDF5 format first (MATLAB v7.3+)
                    if h5py is not None:
                        try:
                            with h5py.File(str(mat_file), 'r') as f:
                                datasets = list(f.keys())
                                
                                # Try common variable names
                                for var_name in ['bw', 'bw_1', 'BW', 'mask', 'segmentation', 'roi_mask', 'rme']:
                                    if var_name in f:
                                        data = np.array(f[var_name], dtype=bool)
                                        mask = data
                                        break
                                
                                # If not found, use first non-metadata array
                                if mask is None:
                                    for key in datasets:
                                        if not key.startswith('__'):
                                            data = np.array(f[key])
                                            if data.ndim >= 2:
                                                mask = data.astype(bool)
                                                break
                        except Exception as hdf_error:
                            pass  # Fall back to scipy
                    
                    # Fallback to scipy for older MAT format
                    if mask is None and sio is not None:
                        try:
                            mat_data = sio.loadmat(str(mat_file))
                            
                            # Try common names
                            for key in mat_data.keys():
                                if not key.startswith('__') and isinstance(mat_data[key], np.ndarray):
                                    potential_mask = mat_data[key]
                                    # Check if it looks like a binary mask (2D, mostly 0s and 1s)
                                    if potential_mask.ndim == 2 and np.all(np.isin(potential_mask, [0, 1, True, False])):
                                        mask = potential_mask.astype(bool)
                                        break
                        except Exception as scipy_error:
                            pass
                    
                    if mask is None:
                        print(f"  WARNING: Could not find binary mask in {mat_file.name}")
                        continue
                    
                    # Ensure 2D
                    if mask.ndim > 2:
                        mask = mask[0]
                    
                    # Transpose if needed (MATLAB convention fix)
                    if transpose_masks:
                        mask = mask.T
                    
                    # Initialize combined mask if needed
                    if combined_mask is None:
                        combined_mask = np.zeros(mask.shape, dtype=np.uint32)
                    
                    # Ensure shapes match (in case of size variations)
                    if mask.shape != combined_mask.shape:
                        # Resize if needed
                        from scipy.ndimage import zoom
                        zoom_factors = (combined_mask.shape[0] / mask.shape[0],
                                      combined_mask.shape[1] / mask.shape[1])
                        mask = zoom(mask.astype(float), zoom_factors, order=0).astype(bool)
                    
                    # Add this cell to the combined mask
                    combined_mask[mask] = cell_id
                    cell_id += 1
                    
                except Exception as e:
                    print(f"  ERROR loading {mat_file.name}: {e}")
                    continue
            
            if combined_mask is None or np.max(combined_mask) == 0:
                print(f"WARNING: No valid masks found in {roiset_folder.name}")
                return None
            
            return combined_mask
            
        except Exception as e:
            print(f"ERROR in load_roiset_masks: {e}")
            return None
    
    def load_pair(self, pair: Dict) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Load an image-mask pair.
        
        Extracts the left channel from the TIFF image (images are 428×856 with 2 
        channels side-by-side, we need just the left 428×428).
        
        Parameters:
        -----------
        pair : Dict
            Dictionary with 'image' and 'roiset' keys
            
        Returns:
        --------
        Tuple[np.ndarray, np.ndarray] : (image, mask) or (None, None) if failed
        """
        image = self.load_image(pair['image'])
        mask = self.load_roiset_masks(pair['roiset'])
        
        # Extract left channel if image has width 856 (two 428-pixel channels side-by-side)
        if image is not None:
            if image.ndim == 3:
                # Image shape: (Z, H, W) - extract left channel
                if image.shape[2] == 856:
                    image = image[:, :, :428]  # Keep only left 428 pixels
            elif image.ndim == 2:
                # Image shape: (H, W) - extract left channel
                if image.shape[1] == 856:
                    image = image[:, :428]  # Keep only left 428 pixels
        
        return image, mask
    
    def get_train_pairs(self) -> List[Dict]:
        """Get training set pairs."""
        return [self.pairs[i] for i in self.train_indices]
    
    def get_val_pairs(self) -> List[Dict]:
        """Get validation set pairs."""
        return [self.pairs[i] for i in self.val_indices]
    
    def get_dataset_statistics(self, force_recompute: bool = False) -> Dict:
        """
        Compute dataset statistics.
        
        Parameters:
        -----------
        force_recompute : bool
            Whether to recompute stats
            
        Returns:
        --------
        Dict : Statistics about the dataset
        """
        if self._stats_cache is not None and not force_recompute:
            return self._stats_cache
        
        print("Computing dataset statistics...")
        
        stats = {
            'total_images': len(self.pairs),
            'train_images': len(self.train_indices),
            'val_images': len(self.val_indices),
            'total_cells': 0,
            'train_cells': 0,
            'val_cells': 0,
            'cell_sizes_pixels': [],
            'image_sizes': [],
            'images_with_cells': 0,
            'images_without_cells': 0,
        }
        
        for i, pair in enumerate(self.pairs):
            image, mask = self.load_pair(pair)
            if image is None or mask is None:
                continue
            
            # Get image size (first 2D dimensions)
            if image.ndim > 2:
                shape_sorted = sorted(enumerate(image.shape), key=lambda x: x[1], reverse=True)
                spatial_dims = sorted([shape_sorted[0][0], shape_sorted[1][0]])
                if spatial_dims == [1, 2]:
                    h, w = image.shape[1], image.shape[2]
                elif spatial_dims == [0, 1]:
                    h, w = image.shape[0], image.shape[1]
                else:
                    h, w = image.shape[0], image.shape[1]
            else:
                h, w = image.shape
            
            stats['image_sizes'].append((h, w))
            
            # Count cells
            unique_labels = np.unique(mask)
            n_cells = len(unique_labels) - 1  # Exclude background (0)
            stats['total_cells'] += n_cells
            
            if i in self.train_indices:
                stats['train_cells'] += n_cells
            else:
                stats['val_cells'] += n_cells
            
            # Cell sizes
            if n_cells > 0:
                stats['images_with_cells'] += 1
                for cell_label in unique_labels:
                    if cell_label > 0:
                        cell_pixels = np.sum(mask == cell_label)
                        stats['cell_sizes_pixels'].append(cell_pixels)
            else:
                stats['images_without_cells'] += 1
        
        # Compute cell size statistics
        if stats['cell_sizes_pixels']:
            stats['cell_size_mean'] = float(np.mean(stats['cell_sizes_pixels']))
            stats['cell_size_median'] = float(np.median(stats['cell_sizes_pixels']))
            stats['cell_size_std'] = float(np.std(stats['cell_sizes_pixels']))
            stats['cell_size_min'] = float(np.min(stats['cell_sizes_pixels']))
            stats['cell_size_max'] = float(np.max(stats['cell_sizes_pixels']))
        
        if stats['image_sizes']:
            stats['image_size_mean'] = tuple(np.mean(stats['image_sizes'], axis=0).astype(int))
        
        self._stats_cache = stats
        return stats
    
    def print_statistics(self):
        """Print dataset statistics."""
        stats = self.get_dataset_statistics()
        
        print("\n" + "="*60)
        print("DATASET STATISTICS")
        print("="*60)
        print(f"Total images: {stats['total_images']}")
        print(f"  Train: {stats['train_images']}")
        print(f"  Val: {stats['val_images']}")
        print(f"Total cells: {stats['total_cells']}")
        print(f"  Train: {stats['train_cells']}")
        print(f"  Val: {stats['val_cells']}")
        print(f"Images with cells: {stats['images_with_cells']}")
        print(f"Images without cells: {stats['images_without_cells']}")
        if stats['cell_sizes_pixels']:
            print(f"\nCell sizes (pixels):")
            print(f"  Mean: {stats['cell_size_mean']:.1f}")
            print(f"  Median: {stats['cell_size_median']:.1f}")
            print(f"  Std: {stats['cell_size_std']:.1f}")
            print(f"  Min: {stats['cell_size_min']:.1f}")
            print(f"  Max: {stats['cell_size_max']:.1f}")
        if stats['image_sizes']:
            print(f"Average image size: {stats['image_size_mean']}")
        print("="*60 + "\n")


def load_and_validate_dataset(patient_folder: Path) -> LeukemiaFlDataset:
    """
    Load and validate a Leukemia FL Images dataset.
    
    Parameters:
    -----------
    patient_folder : Path
        Path to patient folder
        
    Returns:
    --------
    LeukemiaFlDataset : Loaded dataset
    """
    print(f"Loading dataset from: {patient_folder}")
    dataset = LeukemiaFlDataset(patient_folder)
    dataset.print_statistics()
    return dataset


if __name__ == "__main__":
    # Example usage
    patient_folder = Path(r"D:\Leukemia FL Images\Patient 5A")
    dataset = load_and_validate_dataset(patient_folder)
