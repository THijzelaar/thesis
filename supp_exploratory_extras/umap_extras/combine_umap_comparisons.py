"""
Combine individual seed UMAP plots into clean comparison grids.
Loads SVG files from seed_* directories and creates 2x2 comparison plots.
Removes titles for clean, minimal appearance.
Combines SVGs directly (keeps original SVG format).
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import xml.dom.minidom as minidom

def remove_svg_title(svg_path):
    """
    Remove title elements and visible title text from SVG file.
    Specifically targets Matplotlib-style titles like "Track level UMAP", etc.
    """
    try:
        import re
        
        # Read the SVG file as text
        with open(svg_path, 'r', encoding='utf-8') as f:
            svg_content = f.read()
        
        # Remove <title> tags and their content
        svg_content = re.sub(r'<title[^>]*>.*?</title>', '', svg_content, flags=re.DOTALL)
        
        # Remove <text> and </text> elements that are likely titles
        # Look for text elements that contain "level" (Track level, Cell level, Patient level)
        # This regex finds text elements that span multiple lines and contain "level"
        svg_content = re.sub(r'<text[^>]*>.*?level.*?</text>', '', svg_content, flags=re.DOTALL | re.IGNORECASE)
        
        # Also remove individual <tspan> elements within text that contain "level"
        svg_content = re.sub(r'<tspan[^>]*>.*?level.*?</tspan>', '', svg_content, flags=re.DOTALL | re.IGNORECASE)
        
        # Write back to file
        with open(svg_path, 'w', encoding='utf-8') as f:
            f.write(svg_content)
        
        return True
    except Exception as e:
        print(f"  Could not remove title from {svg_path.name}: {e}")
        return False


def combine_svg_files(svg_paths, output_path, layout='2x2'):
    """
    Combine multiple SVG files into a single SVG grid.
    
    Parameters:
    -----------
    svg_paths : list of Path
        Paths to SVG files to combine
    output_path : Path
        Output path for combined SVG
    layout : str
        Grid layout ('2x2', '1x4', etc.)
    """
    import re
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Register namespace to avoid duplicate declarations
    ET.register_namespace('svg', 'http://www.w3.org/2000/svg')
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    
    # Parse all SVGs to get their viewBox and content
    svgs_data = []
    for svg_path in svg_paths:
        try:
            tree = ET.parse(svg_path)
            root = tree.getroot()
            
            # Get viewBox
            viewbox = root.get('viewBox', '0 0 800 800')
            vb_parts = viewbox.split()
            vb_x, vb_y, vb_width, vb_height = float(vb_parts[0]), float(vb_parts[1]), float(vb_parts[2]), float(vb_parts[3])
            
            # Get all child elements (the actual plot content)
            svgs_data.append({
                'path': svg_path,
                'root': root,
                'viewbox': viewbox,
                'width': vb_width,
                'height': vb_height
            })
        except Exception as e:
            print(f"  Error reading {svg_path.name}: {e}")
            continue
    
    if not svgs_data:
        print(f"  No valid SVG files found")
        return
    
    # Determine grid layout
    n_images = len(svgs_data)
    if n_images == 4:
        ncols, nrows = 2, 2
    elif n_images == 3:
        ncols, nrows = 3, 1
    elif n_images == 2:
        ncols, nrows = 2, 1
    else:
        ncols, nrows = 1, n_images
    
    # Use size of first image as reference
    img_width = svgs_data[0]['width']
    img_height = svgs_data[0]['height']
    padding = 20
    
    # Calculate total dimensions
    total_width = ncols * img_width + (ncols - 1) * padding
    total_height = nrows * img_height + (nrows - 1) * padding
    
    # Build combined SVG manually to avoid namespace issues
    svg_lines = []
    svg_lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    svg_lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {total_width} {total_height}" width="{int(total_width)}" height="{int(total_height)}">')
    svg_lines.append(f'  <rect width="{int(total_width)}" height="{int(total_height)}" fill="white"/>')
    
    # Place each SVG in the grid
    for idx, svg_data in enumerate(svgs_data):
        row = idx // ncols
        col = idx % ncols
        x = col * (img_width + padding)
        y = row * (img_height + padding)
        
        svg_lines.append(f'  <g transform="translate({x}, {y})">')
        
        # Get the raw XML of children without the root element
        source_root = svg_data['root']
        for child in source_root:
            # Convert child to string and clean it
            child_str = ET.tostring(child, encoding='unicode')
            
            # Remove only the default SVG namespace if present
            # This prevents duplicate namespace declarations
            child_str = re.sub(r' xmlns="http://www\.w3\.org/2000/svg"(?=[\s/>])', '', child_str)
            
            # Indent the content
            indented = '\n'.join(['    ' + line for line in child_str.split('\n')])
            svg_lines.append(indented)
        
        svg_lines.append('  </g>')
    
    svg_lines.append('</svg>')
    
    # Write the combined SVG
    combined_svg = '\n'.join(svg_lines)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(combined_svg)
    
    print(f"  Saved combined SVG: {output_path.name}")
    print(f"    Grid: {ncols}x{nrows}, Size: {int(total_width)}x{int(total_height)}")


def combine_seed_comparisons(receptor_output_dir, level='track', n_seeds=4):
    """
    Combine individual seed UMAP plots into a single comparison SVG.
    
    Parameters:
    -----------
    receptor_output_dir : Path
        Path to receptor output directory containing seed_* folders
    level : str
        Level to process ('track', 'cell', or 'patient')
    n_seeds : int
        Number of seeds to include in comparison
    """
    receptor_output_dir = Path(receptor_output_dir)
    
    # Find all seed directories
    seed_dirs = sorted([d for d in receptor_output_dir.glob('seed_*') if d.is_dir()])
    seed_dirs = seed_dirs[:n_seeds]
    
    if len(seed_dirs) == 0:
        print(f"  No seed directories found in {receptor_output_dir}")
        return
    
    print(f"\n  Found {len(seed_dirs)} seed directories")
    
    # Locate the colored UMAP plots for each seed
    svg_files = []
    for seed_dir in seed_dirs:
        svg_path = seed_dir / f'{level}_level' / f'{level}_level_umap_uncolored.svg'
        if svg_path.exists():
            svg_files.append((seed_dir.name, svg_path))
            print(f"    Found {level} plot for {seed_dir.name}")
        else:
            print(f"    Missing {svg_path.relative_to(receptor_output_dir)}")
    
    if len(svg_files) == 0:
        print(f"  No UMAP plots found for {level} level")
        return
    
    # Remove titles from SVG files (clean appearance)
    print(f"\n  Removing titles and text labels from SVG files...")
    for seed_name, svg_path in svg_files:
        remove_svg_title(svg_path)
    
    # Combine SVGs directly
    print(f"\n  Combining SVG files...")
    svg_paths = [svg_path for _, svg_path in svg_files]
    
    output_dir = receptor_output_dir / 'seed_comparison'
    output_file = output_dir / f'{receptor_output_dir.name}_{level}_level_seed_comparison.svg'
    
    combine_svg_files(svg_paths, output_file)
    
    return output_file


def process_all_receptors(base_output_dir, n_seeds=4):
    """
    Process all receptors and create comparison plots for each level.
    
    Parameters:
    -----------
    base_output_dir : str or Path
        Base output directory containing receptor folders
    n_seeds : int
        Number of seeds to include in comparisons
    """
    base_output_dir = Path(base_output_dir)
    
    # Find all receptor directories
    receptor_dirs = sorted([d for d in base_output_dir.glob('*') if d.is_dir() and (d / 'seed_42').exists()])
    
    if len(receptor_dirs) == 0:
        print(f"No receptor directories found in {base_output_dir}")
        return
    
    print(f"\n{'='*80}")
    print(f"COMBINING UMAP SEED COMPARISONS")
    print(f"{'='*80}")
    print(f"Base output directory: {base_output_dir}")
    print(f"Receptors found: {len(receptor_dirs)}")
    
    # Process each receptor
    for receptor_dir in receptor_dirs:
        receptor_name = receptor_dir.name
        print(f"\n{'='*80}")
        print(f"PROCESSING RECEPTOR: {receptor_name}")
        print(f"{'='*80}")
        
        # Create comparison plots for each level
        for level in ['track', 'cell', 'patient']:
            print(f"\n{level.upper()} Level:")
            try:
                combine_seed_comparisons(receptor_dir, level=level, n_seeds=n_seeds)
            except Exception as e:
                print(f"  Error: {type(e).__name__}: {str(e)[:150]}")
    
    print(f"\n{'='*80}")
    print(f"COMPARISON GENERATION COMPLETE!")
    print(f"{'='*80}")
    print(f"SVG comparison images saved to: seed_comparison/ subdirectories")


if __name__ == '__main__':
    # Example usage

    base_dir = Path(r'C:\\Users\\20203080\\OneDrive - TU Eindhoven\\Documents\\Uni\\Thesis\\Results\\Leukemia_split\\leukemia_analysis\\multi_level_umap')

    n_seeds = 4
    
    process_all_receptors(base_dir, n_seeds=n_seeds)
