"""
Save left-half copies of TIFF reference images without changing pixel values.

Targets:
- D:\Exp1\Reference
- D:\Exp2\Reference

Output:
- <target>\split_left_halves\<original_filename>.tif
"""

from pathlib import Path
from tifffile import imread, imwrite

REFERENCE_DIRS = [
    Path(r"D:\Exp1\Reference"),
    Path(r"D:\Exp2\Reference"),
]


def save_left_halves(root: Path) -> int:
    out_dir = root / "split_left_halves"
    out_dir.mkdir(parents=True, exist_ok=True)

    tiff_files = sorted([*root.glob("*.tif"), *root.glob("*.tiff")])
    saved = 0

    for tif_path in tiff_files:
        arr = imread(str(tif_path))
        if arr.ndim < 2:
            print(f"Skipping {tif_path.name}: ndim < 2")
            continue

        # Keep all leading dims and split only the final width axis.
        left_half = arr[..., : arr.shape[-1] // 2]
        imwrite(str(out_dir / tif_path.name), left_half)
        saved += 1

    return saved


def main() -> None:
    for ref_dir in REFERENCE_DIRS:
        if not ref_dir.exists():
            print(f"Missing directory: {ref_dir}")
            continue

        saved = save_left_halves(ref_dir)
        print(f"{ref_dir}: saved {saved} left-half TIFF image(s)")


if __name__ == "__main__":
    main()
