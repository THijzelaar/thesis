"""
Interactive Cellpose Hyperparameter Optimization Notebook
=========================================================

This is a simplified script to run in an interactive Python environment
(VS Code interactive window, Jupyter, IPython, etc.)

Just configure the settings below and run!
"""

# =============================================================================
# CONFIGURATION - Change these values for your dataset
# =============================================================================

# Your data directory structure:
#   D:\Exp1\
#       Reference\
#           Exp1_FOV0.tif
#           Exp1_FOV1.tif
#           ...
#       Masks\
#           Exp1_FOV0_mask.tif
#           Exp1_FOV1_mask.tif
#           ...

DATA_DIR = r"D:\Exp1"
OUTPUT_DIR = r"D:\Exp1_hyperopt"
MODEL_TYPE = 'cpsam'  # or 'cyto3', 'cyto2', 'cyto', 'nuclei'
N_IMAGES = 5  # Number of images to test
USE_GPU = True
QUICK_MODE = False  # Set to True for faster testing with fewer parameters
FOCUS_MODE = 'flow'  # 'flow' is best for your large cell splitting issue

# =============================================================================
# QUICK START
# =============================================================================
# 1. Run this cell to set up
# 2. Then run either:
#    - run_quick_test()     <- Fast test (2 images, quick mode)
#    - run_full_optimization()  <- Full test with your config
# =============================================================================

import sys
from pathlib import Path

# Add parent directory to path for imports
deepspt_gui_dir = Path(r"c:\Users\20203080\OneDrive - TU Eindhoven\Documents\Uni\Thesis\Scripts\DeepSPT_GUI")
if str(deepspt_gui_dir) not in sys.path:
    sys.path.insert(0, str(deepspt_gui_dir))

# Import the hyperopt module
from cellpose_hyperopt import run_quick_test, run_full_optimization, main

print("✓ Cellpose hyperparameter optimization module loaded!")
print()
print("Available functions:")
print("  run_quick_test()           - Quick test (2 images, fast)")
print("  run_full_optimization()    - Full test with configured settings")
print("  main(...)                  - Custom parameters")
print()
print(f"Current configuration:")
print(f"  Data dir: {DATA_DIR}")
print(f"  Output dir: {OUTPUT_DIR}")
print(f"  Model: {MODEL_TYPE}")
print(f"  GPU: {USE_GPU}")
print(f"  Focus: {FOCUS_MODE}")
print()
print("To run: Just call one of the functions above!")
print("  Example: results = run_quick_test()")

# =============================================================================
# QUICK TEST - Run this for a fast test
# =============================================================================
print("\n" + "="*60)
print("READY! Choose one:")
print("="*60)
print()
print("# For quick test (2 images, ~5-10 min):")
print("results = run_quick_test()")
print()
print("# For full optimization (5 images, ~20-40 min):")
print("results = run_full_optimization()")
print()
print("# For custom parameters:")
print("results = main(data_dir=r'D:\\Exp1', n_images=3, quick_mode=True)")
