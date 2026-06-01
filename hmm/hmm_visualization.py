#!/usr/bin/env python3
"""
Visualize HMM models from JSON files using NetworkX.

This script loads HMM models saved in the legacy JSON format and creates
beautiful network visualizations showing the states, transitions, and
emission parameters.

Features:
- Load multiple HMM models from JSON files
- Visualize state transition graphs with NetworkX
- Display emission distribution parameters
- Color-code states by emission distribution properties
- Save high-quality plots as PNG/PDF files

Usage:
    python visualize_hmm_models.py
    python visualize_hmm_models.py --input_dir models/ --output_dir plots/
    python visualize_hmm_models.py --file_pattern "*leukemia*.json"
"""

import argparse
import json
import sys
import matplotlib.pyplot as plt
from utils import setup_plot_style, FONT_SIZES
setup_plot_style('paper')
import matplotlib.patches as patches
import networkx as nx
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import seaborn as sns
import pickle

for stream in (sys.stdout, sys.stderr):
    try:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Import centralized color configuration
try:
    from utils.color_config import (
        STATE_COLORS, STATE_COLORS_1_BASED,
        get_state_color, get_state_colormap, get_state_colors_as_list
    )
    from utils.config import output_hmm_models_viz
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from utils.color_config import (
        STATE_COLORS, STATE_COLORS_1_BASED,
        get_state_color, get_state_colormap, get_state_colors_as_list
    )
    from utils.config import output_hmm_models_viz

# Use centralized style from utils; color palette comes from color_config


def load_hmm_json(json_path: Path) -> Dict:
    """Load HMM model from JSON file.
    
    Args:
        json_path: Path to the JSON file containing the HMM model
        
    Returns:
        Dictionary containing the HMM model structure
    """
    with open(json_path, 'r') as f:
        model_data = json.load(f)
    return model_data


def load_state_frequencies_from_cache(cache_dir: Path, dataset_name: str, 
                                     model_type: str, n_components: int) -> Optional[Dict[str, float]]:
    """Load state frequencies from cache files created by analyze_hmm_state_distributions.py.
    
    Args:
        cache_dir: Path to the cache directory (output_folder from analyze_hmm_state_distributions.py)
        dataset_name: Name of the dataset (e.g., 'Cell Lines', 'Leukemia')
        model_type: Type of model ('step_lengths' or 'diffusion_speeds')
        n_components: Number of components (3 or 4)
        
    Returns:
        Dictionary mapping state names to their frequencies (percentages), or None if not found
    """
    try:
        # Construct cache filename
        safe_name = dataset_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        cache_file = cache_dir / "predictions_cache" / f"predictions_{safe_name}_{model_type}_n{n_components}.pkl"
        
        if not cache_file.exists():
            print(f"Cache file not found: {cache_file}")
            return None
            
        # Load cached predictions
        with open(cache_file, 'rb') as f:
            states = pickle.load(f)
            
        if not states:
            return None
            
        # Calculate state frequencies
        state_counts = np.bincount(states, minlength=n_components)
        total_states = len(states)
        state_frequencies = {}
        
        for i in range(n_components):
            frequency = (state_counts[i] / total_states) * 100
            state_frequencies[f'State {i}'] = frequency
            
        print(f"Loaded state frequencies for {dataset_name} {model_type} n={n_components}")
        return state_frequencies
        
    except Exception as e:
        print(f"Error loading state frequencies: {e}")
        return None


def load_state_frequencies_from_data(data_path: Path, model_path: Path, 
                                    model_type: str = 'step_lengths') -> Optional[Dict[str, float]]:
    """Load state frequencies by predicting states from data using an HMM model.
    
    This function requires pomegranate to be available for model loading and prediction.
    
    Args:
        data_path: Path to CSV data file
        model_path: Path to HMM model JSON file
        model_type: Type of analysis ('step_lengths' or 'diffusion_speeds')
        
    Returns:
        Dictionary mapping state names to their frequencies (percentages), or None if error
    """
    try:
        # Try to import pomegranate for model loading
        try:
            from pomegranate import HiddenMarkovModel
        except ImportError:
            print("Warning: pomegranate not available. Cannot predict states from data.")
            return None
            
        # Load model
        with open(model_path, 'r') as f:
            json_model = f.read()
        model = HiddenMarkovModel.from_json(json_model)
        
        # Load and process data (simplified version)
        df = pd.read_csv(data_path)
        
        # This is a simplified example - you would need to adapt this
        # based on your specific data format and processing requirements
        print(f"Loaded data from {data_path} and model from {model_path}")
        print("Note: This function needs to be customized for your specific data format")
        
        return None  # Placeholder - implement based on your data format
        
    except Exception as e:
        print(f"Error loading state frequencies from data: {e}")
        return None


def extract_model_info(model_data: Dict) -> Tuple[List, List, Dict]:
    """Extract states, transitions, and parameters from HMM model data.
    
    Args:
        model_data: Dictionary containing the HMM model structure
        
    Returns:
        Tuple containing:
        - states: List of state information
        - transitions: List of transition edges with probabilities
        - params: Dictionary of model parameters
    """
    states = []
    transitions = []
    
    # Extract emission states (exclude start/end states)
    emission_states = [state for state in model_data['states'] 
                      if state['distribution'] is not None]
    
    # Extract transitions from edges
    for edge in model_data['edges']:
        from_idx, to_idx, prob, _, _ = edge
        
        # Get state names
        from_name = None
        to_name = None
        
        if from_idx == model_data['start_index']:
            from_name = "START"
        elif from_idx == model_data['end_index']:
            from_name = "END"
        else:
            from_name = model_data['states'][from_idx]['name']
            
        if to_idx == model_data['start_index']:
            to_name = "START"
        elif to_idx == model_data['end_index']:
            to_name = "END"
        else:
            to_name = model_data['states'][to_idx]['name']
        
        if prob > 1e-6:  # Only include significant transitions
            transitions.append({
                'from': from_name,
                'to': to_name,
                'probability': prob,
                'from_idx': from_idx,
                'to_idx': to_idx
            })
    
    # Extract state parameters
    for i, state in enumerate(emission_states):
        if state['distribution'] and state['distribution']['name'] == 'NormalDistribution':
            mean, std = state['distribution']['parameters']
            states.append({
                'name': state['name'],
                'index': i,
                'mean': mean,
                'std': std,
                'type': 'emission'
            })
    
    # Add start and end states
    states.append({'name': 'START', 'index': model_data['start_index'], 'type': 'start'})
    states.append({'name': 'END', 'index': model_data['end_index'], 'type': 'end'})
    
    params = {
        'n_states': len(emission_states),
        'model_name': model_data.get('name', 'Unknown')
    }
    
    return states, transitions, params


def create_hmm_graph(states: List, transitions: List) -> nx.DiGraph:
    """Create a NetworkX directed graph from HMM states and transitions.
    
    Only includes emission states (no START/END states) and transitions between them.
    
    Args:
        states: List of state information
        transitions: List of transition information
        
    Returns:
        NetworkX DiGraph representing the HMM (emission states only)
    """
    G = nx.DiGraph()
    
    # Add only emission nodes (states)
    for state in states:
        if state['type'] == 'emission':
            node_attrs = {
                'type': state['type'],
                'name': state['name'],
                'mean': state['mean'],
                'std': state['std']
            }
            G.add_node(state['name'], **node_attrs)
    
    # Add only transitions between emission states
    for trans in transitions:
        # Skip transitions involving START or END states
        if ('START' not in trans['from'] and 'END' not in trans['from'] and
            'START' not in trans['to'] and 'END' not in trans['to']):
            # Only add edge if both nodes exist in graph
            if trans['from'] in G.nodes() and trans['to'] in G.nodes():
                G.add_edge(trans['from'], trans['to'], 
                          probability=trans['probability'],
                          weight=trans['probability'])
    
    return G


def sort_states_by_mean(states: List, transitions: List) -> Tuple[List, List]:
    """Sort HMM states from lowest to highest and update transitions accordingly.

    This function reorders states by their emission distribution means (ascending order)
    and properly updates all transition references to maintain the correct connectivity.
    
    Args:
        states: List of state information
        transitions: List of transition information
        
    Returns:
        Tuple containing:
        - sorted_states: List of states sorted by mean (highest to lowest)
        - updated_transitions: List of transitions with updated state references
    """
    # Separate emission states from start/end states
    emission_states = [s for s in states if s['type'] == 'emission']
    other_states = [s for s in states if s['type'] != 'emission']
    
    if not emission_states:
        return states, transitions
    
    # Sort emission states by mean (highest to lowest)
    sorted_emission_states = sorted(emission_states, 
                                   key=lambda x: x['mean'])
    
    # Create mapping from old state names to new sorted names
    old_to_new_mapping = {}
    new_to_old_mapping = {}
    
    for i, state in enumerate(sorted_emission_states):
        old_name = state['name']
        new_name = f"s{i}"  # Rename to s0, s1, s2, ... in order of decreasing mean
        
        old_to_new_mapping[old_name] = new_name
        new_to_old_mapping[new_name] = old_name
        
        # Update the state name
        state['name'] = new_name
        state['sorted_index'] = i
        state['original_name'] = old_name
    
    # Combine sorted emission states with other states
    sorted_states = sorted_emission_states + other_states
    
    # Update transitions to use new state names
    updated_transitions = []
    for trans in transitions:
        updated_trans = trans.copy()
        
        # Update 'from' state name if it's an emission state
        if trans['from'] in old_to_new_mapping:
            updated_trans['from'] = old_to_new_mapping[trans['from']]
        
        # Update 'to' state name if it's an emission state
        if trans['to'] in old_to_new_mapping:
            updated_trans['to'] = old_to_new_mapping[trans['to']]
        
        updated_transitions.append(updated_trans)
    
    # Print sorting information
    print("States sorted by mean (highest to lowest):")
    for i, state in enumerate(sorted_emission_states):
        print(f"  {state['name']}: μ={state['mean']:.3f} (was {state['original_name']})")
    
    return sorted_states, updated_transitions


def create_sorted_hmm_graph(states: List, transitions: List) -> Tuple[nx.DiGraph, Dict]:
    """Create HMM graph with states sorted by mean and return mapping info.
    
    Args:
        states: List of state information
        transitions: List of transition information
        
    Returns:
        Tuple containing:
        - G: NetworkX DiGraph with sorted states
        - sort_info: Dictionary containing sorting information
    """
    # Sort states and update transitions
    sorted_states, updated_transitions = sort_states_by_mean(states, transitions)
    
    # Create graph using the existing function
    G = create_hmm_graph(sorted_states, updated_transitions)
    
    # Create sorting information
    emission_states = [s for s in sorted_states if s['type'] == 'emission']
    sort_info = {
        'n_states': len(emission_states),
        'state_order': [(s['name'], s['mean'], s.get('original_name', s['name'])) 
                       for s in emission_states],
        'sorted': True
    }
    
    return G, sort_info


def plot_hmm_network(G: nx.DiGraph, title: str = "HMM Network", 
                    figsize: Tuple[int, int] = (12, 8),
                    save_path: Optional[Path] = None,
                    state_frequencies: Optional[Dict[str, float]] = None,
                    model_type: Optional[str] = None,
                    node_size_scale: float = 1.0,
                    font_size_scale: float = 1.0) -> plt.Figure:
    """Create a clean visualization of the HMM network.
    
    Features:
    - Places emission states in corners
    - Shows probabilities clearly on edges
    - Filters out low probability edges (<=0.05) and self-loops
    - Clean layout without legend
    - Readable node and edge labels
    - Scales node sizes based on state frequencies (if provided)
    - Adapts units based on model type
    
    Args:
        G: NetworkX DiGraph representing the HMM (emission states only)
        title: Title for the plot
        figsize: Figure size as (width, height)
        save_path: Optional path to save the plot
        state_frequencies: Optional dict mapping state names to their frequencies/percentages
        model_type: Type of model ('step_lengths' or 'diffusion_speeds') for unit conversion
        node_size_scale: Multiplier for node sizes (default 1.0)
        font_size_scale: Multiplier for font sizes (default 1.0)
        
    Returns:
        matplotlib Figure object
    """
    fig, ax1 = plt.subplots(1, 1, figsize=figsize)
    
    # === Main network plot ===
    emission_nodes = list(G.nodes())
    n_states = len(emission_nodes)
    
    if n_states == 0:
        ax1.text(0.5, 0.5, "No emission states found", ha='center', va='center')
        ax1.set_title(title, fontsize=FONT_SIZES['annotation'], fontweight='bold')
        ax1.axis('off')
        return fig
    
    # Create corner positions for states
    pos = {}
    if n_states == 1:
        pos[emission_nodes[0]] = (0.5, 0.5)
    elif n_states == 2:
        pos[emission_nodes[0]] = (0.2, 0.8)   # top-left
        pos[emission_nodes[1]] = (0.8, 0.2)   # bottom-right
    elif n_states == 3:
        pos[emission_nodes[0]] = (0.2, 0.8)   # top-left
        pos[emission_nodes[1]] = (0.8, 0.8)   # top-right
        pos[emission_nodes[2]] = (0.5, 0.2)   # bottom-center
    elif n_states == 4:
        pos[emission_nodes[0]] = (0.2, 0.8)   # top-left
        pos[emission_nodes[1]] = (0.8, 0.8)   # top-right
        pos[emission_nodes[2]] = (0.2, 0.2)   # bottom-left
        pos[emission_nodes[3]] = (0.8, 0.2)   # bottom-right
    else:
        # For more than 4 states, arrange in a circle
        angles = np.linspace(0, 2*np.pi, n_states, endpoint=False)
        for i, node in enumerate(emission_nodes):
            x = 0.5 + 0.3 * np.cos(angles[i])
            y = 0.5 + 0.3 * np.sin(angles[i])
            pos[node] = (x, y)

    # Filter edges by probability threshold (remove edges <= 0.01 and self-loops)
    filtered_edges = [(u, v) for u, v in G.edges() if G[u][v]['probability'] > 0.01 and u != v]
    
    # Create a filtered graph for visualization
    G_filtered = nx.DiGraph()
    G_filtered.add_nodes_from(G.nodes(data=True))
    for u, v in filtered_edges:
        G_filtered.add_edge(u, v, **G[u][v])
    
    # Color nodes by emission distribution mean using custom state colors
    # Map states to their custom colors
    node_colors = []
    for n in emission_nodes:
        # Try to extract state number (assuming node names like 0, 1, 2, 3 or "State 0", etc.)
        if isinstance(n, int):
            state_idx = n
        elif isinstance(n, str):
            # Extract number from string like "State 0"
            import re
            match = re.search(r'\d+', n)
            state_idx = int(match.group()) if match else 0
        else:
            state_idx = 0
        
        # Get custom color for this state (using 0-based indexing)
        color = get_state_color(state_idx, one_based=False)
        node_colors.append(color)
    
    # Calculate node sizes based on state frequencies (if provided)
    if state_frequencies is not None:
        # Scale node sizes based on state frequencies
        # Base size range: 200-2000 pixels
        base_size = 200 * node_size_scale
        max_additional_size = 1800 * node_size_scale
        
        # Get frequencies for the nodes in the graph
        node_frequencies = []
        for node in emission_nodes:
            # Try different state name formats
            freq = state_frequencies.get(node, 0)
            if freq == 0:
                # Try with 'State ' prefix
                freq = state_frequencies.get(f'State {node}', 0)
            if freq == 0:
                # Try mapping s0->State 0, s1->State 1, etc.
                if node.startswith('s') and node[1:].isdigit():
                    state_num = node[1:]
                    freq = state_frequencies.get(f'State {state_num}', 0)
            node_frequencies.append(freq)
        
        if max(node_frequencies) > 0:
            # Normalize frequencies to 0-1 range
            max_freq = max(node_frequencies)
            normalized_freqs = [freq / max_freq for freq in node_frequencies]
            
            # Calculate node sizes: base_size + (normalized_frequency * max_additional_size)
            node_sizes = [base_size + (norm_freq * max_additional_size) 
                         for norm_freq in normalized_freqs]
        else:
            # If no frequencies found, use default size
            node_sizes = [500 * node_size_scale] * len(emission_nodes)
            print(f"Warning: No matching state frequencies found. Available states: {list(state_frequencies.keys()) if state_frequencies else 'None'}")
            print(f"Graph nodes: {emission_nodes}")
    else:
        # Default node size if no frequencies provided
        node_sizes = [500 * node_size_scale] * len(emission_nodes)
    
    # Draw nodes with scaled sizes
    nx.draw_networkx_nodes(G_filtered, pos, nodelist=emission_nodes, 
                          node_color=node_colors, node_size=node_sizes,
                          alpha=0.9, ax=ax1, edgecolors='black', linewidths=2)
    
    # Separate edge types (self-loops already filtered out)
    if G_filtered.edges():
        regular_edges = [(u, v) for u, v in G_filtered.edges() if u != v]
        
        # Identify bidirectional edges
        bidirectional_pairs = set()
        unidirectional_edges = []
        
        for u, v in regular_edges:
            reverse_exists = (v, u) in regular_edges
            pair_already_processed = (u, v) in bidirectional_pairs or (v, u) in bidirectional_pairs
            
            if reverse_exists and not pair_already_processed:
                bidirectional_pairs.add((u, v))
            elif not reverse_exists:
                unidirectional_edges.append((u, v))
        
        # Draw unidirectional edges with shorter, bigger arrows
        for u, v in unidirectional_edges:
            prob = G_filtered[u][v]['probability']
            
            # Draw edge with larger, more visible arrows
            nx.draw_networkx_edges(G_filtered, pos, edgelist=[(u, v)],
                                 width=5, alpha=0.85, edge_color='steelblue',
                                 arrows=True, arrowsize=30, arrowstyle='-|>',
                                 connectionstyle="arc3,rad=0.05", ax=ax1,
                                 min_source_margin=30, min_target_margin=30)
        
        # Draw bidirectional edges with shorter, bigger arrows
        for u, v in bidirectional_pairs:
            prob_uv = G_filtered[u][v]['probability']
            prob_vu = G_filtered[v][u]['probability']
            
            # Draw first direction with slight curve
            nx.draw_networkx_edges(G_filtered, pos, edgelist=[(u, v)],
                                 width=5, alpha=0.85, edge_color='forestgreen',
                                 arrows=True, arrowsize=28, arrowstyle='-|>',
                                 connectionstyle="arc3,rad=0.15", ax=ax1,
                                 min_source_margin=30, min_target_margin=30)
            
            # Draw reverse direction with opposite curve
            nx.draw_networkx_edges(G_filtered, pos, edgelist=[(v, u)],
                                 width=5, alpha=0.85, edge_color='crimson',
                                 arrows=True, arrowsize=28, arrowstyle='-|>',
                                 connectionstyle="arc3,rad=0.15", ax=ax1,
                                 min_source_margin=30, min_target_margin=30)
    # Add node labels (state name and mean)
    for i, node in enumerate(emission_nodes):
        x, y = pos[node]
        mean_val = G.nodes[node]['mean']
        
        # Convert units based on model type
        if model_type == 'step_lengths':
            # Convert from nm to μm
            display_val = mean_val / 1000.0
            unit_str = "μm"
        elif model_type == 'diffusion_speeds':
            # Already in μm²/s
            display_val = mean_val
            unit_str = "μm²/s"
        else:
            # Unknown type, display as-is
            display_val = mean_val
            unit_str = ""
        
        # State name below node
        ax1.text(x, y-0.13, f"{G.nodes[node]['name']}", 
                ha='center', va='center', fontsize=int(14 * font_size_scale), fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', 
                         edgecolor='black', alpha=0.9))
        
        # Mean value above node with proper units
        # Display with appropriate decimal places
        if unit_str:
            mean_text = f"μ={display_val:.3f} {unit_str}"
            ax1.text(x, y+0.13, mean_text, 
                    ha='center', va='center', fontsize=int(11 * font_size_scale), fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='lightyellow', 
                             edgecolor='orange', alpha=0.9))
        else:
            mean_text = f"μ={display_val:.3f}"
            ax1.text(x, y+0.13, mean_text, 
                    ha='center', va='center', fontsize=int(12 * font_size_scale), fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='lightyellow', 
                             edgecolor='orange', alpha=0.9))
        
        # Add frequency label if available
        if state_frequencies is not None and i < len(node_frequencies):
            freq_val = node_frequencies[i]
            if freq_val > 0:
                ax1.text(x + 0.10, y, f"{freq_val:.1f}%", 
                        ha='center', va='center', fontsize=int(10 * font_size_scale), fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.2", facecolor='lightblue', 
                                 edgecolor='blue', alpha=0.8))
    
    # Add edge labels for probabilities
    edge_labels = {}
    
    # Unidirectional edges
    for u, v in unidirectional_edges:
        prob = G_filtered[u][v]['probability']
        edge_labels[(u, v)] = f'{prob:.3f}'
    
    # Bidirectional edges (need special positioning)
    for u, v in bidirectional_pairs:
        prob_uv = G_filtered[u][v]['probability']
        prob_vu = G_filtered[v][u]['probability']
        
        # Calculate midpoint and offset positions for two labels
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        
        # Perpendicular offset for label positioning
        dx, dy = x2 - x1, y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        if length > 0:
            offset_x, offset_y = -dy/length * 0.08, dx/length * 0.08
            
            # Label for u -> v (offset to one side)
            ax1.text(mid_x - offset_x, mid_y - offset_y, f'{prob_uv:.3f}',
                    ha='center', va='center', fontsize=int(10 * font_size_scale), fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='lightgreen', 
                             alpha=0.8, edgecolor='forestgreen'))
            
            # Label for v -> u (offset to other side)
            ax1.text(mid_x + offset_x, mid_y + offset_y, f'{prob_vu:.3f}',
                    ha='center', va='center', fontsize=int(10 * font_size_scale), fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='lightcoral', 
                             alpha=0.8, edgecolor='crimson'))
    
    # Add regular edge labels (for unidirectional edges)
    if edge_labels:
        nx.draw_networkx_edge_labels(G_filtered, pos, edge_labels, 
                                    font_size=int(10 * font_size_scale),
                                    bbox=dict(boxstyle="round,pad=0.2", 
                                             facecolor='lightblue', alpha=0.8,
                                             edgecolor='steelblue'), ax=ax1)
    
    ax1.set_title(title, fontsize=int(16 * font_size_scale), fontweight='bold')
    
    # Add legend for node size if frequencies are provided
    if state_frequencies is not None and max(node_frequencies) > 0:
        # Add text explanation for node sizing
        legend_text = "Node size ∝ State frequency"
        ax1.text(0.02, 0.98, legend_text, transform=ax1.transAxes, 
                fontsize=int(12 * font_size_scale), fontweight='bold', va='top', ha='left',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', 
                         edgecolor='gray', alpha=0.9))
    
    ax1.axis('off')
    ax1.set_xlim(-0.1, 1.1)
    ax1.set_ylim(-0.1, 1.1)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    return fig


def create_transition_heatmap(G: nx.DiGraph, title: str = "Transition Matrix",
                            save_path: Optional[Path] = None) -> plt.Figure:
    """Create a heatmap of the transition matrix.
    
    Args:
        G: NetworkX DiGraph representing the HMM (emission states only)
        title: Title for the plot
        save_path: Optional path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    # Get all nodes (should be emission states only now)
    emission_nodes = list(G.nodes())
    n_states = len(emission_nodes)
    
    if n_states == 0:
        print("No emission states found for transition matrix")
        return None
    
    # Create transition matrix
    trans_matrix = np.zeros((n_states, n_states))
    
    for i, state_i in enumerate(emission_nodes):
        for j, state_j in enumerate(emission_nodes):
            if G.has_edge(state_i, state_j):
                trans_matrix[i, j] = G[state_i][state_j]['probability']
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    
    im = ax.imshow(trans_matrix, cmap='Blues', aspect='equal')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Transition Probability', rotation=270, labelpad=20)
    
    # Set ticks and labels
    ax.set_xticks(range(n_states))
    ax.set_yticks(range(n_states))
    ax.set_xticklabels(emission_nodes)
    ax.set_yticklabels(emission_nodes)
    
    # Add text annotations
    for i in range(n_states):
        for j in range(n_states):
            text = ax.text(j, i, f'{trans_matrix[i, j]:.3f}',
                          ha="center", va="center", color="black" if trans_matrix[i, j] < 0.5 else "white")
    
    ax.set_title(title, fontsize=FONT_SIZES['subtitle'], fontweight='bold')
    ax.set_xlabel('To State')
    ax.set_ylabel('From State')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Transition heatmap saved to: {save_path}")
    
    return fig


def process_hmm_models(input_dir: Path = Path('.'), 
                      output_dir: Path = Path('./hmm_plots'),
                      file_pattern: str = "*.json",
                      cache_dir: Optional[Path] = None,
                      dataset_name: Optional[str] = None) -> None:
    """Process all HMM JSON files and create visualizations.
    
    Args:
        input_dir: Directory containing JSON model files
        output_dir: Directory to save plot files
        file_pattern: Glob pattern to match JSON files
        cache_dir: Optional path to cache directory from analyze_hmm_state_distributions.py
        dataset_name: Optional dataset name for loading state frequencies
    """
    # Find all JSON files
    json_files = list(input_dir.glob(file_pattern))
    
    if not json_files:
        print(f"No JSON files found matching pattern '{file_pattern}' in {input_dir}")
        return
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Found {len(json_files)} JSON model files")
    
    for json_file in json_files:
        print(f"\nProcessing: {json_file.name}")
        
        try:
            # Load model
            model_data = load_hmm_json(json_file)
            states, transitions, params = extract_model_info(model_data)
            
            print(f"  - States: {params['n_states']}")
            print(f"  - Transitions: {len(transitions)}")
            
            # Extract model information from filename for state frequency loading
            state_frequencies = None
            if cache_dir and dataset_name:
                # Parse model type and n_components from filename
                # Expected format: hmm_{dataset}_{model_type}_n{components}.json
                filename_parts = json_file.stem.split('_')
                if len(filename_parts) >= 4:
                    model_type = '_'.join(filename_parts[2:-1])  # e.g., 'step_lengths'
                    n_comp_str = filename_parts[-1]  # e.g., 'n3'
                    if n_comp_str.startswith('n') and n_comp_str[1:].isdigit():
                        n_components = int(n_comp_str[1:])
                        
                        # Try to load state frequencies
                        state_frequencies = load_state_frequencies_from_cache(
                            cache_dir, dataset_name, model_type, n_components)
                        
                        if state_frequencies:
                            print(f"  - Loaded state frequencies: {state_frequencies}")
                        else:
                            print(f"  - No state frequencies found for {dataset_name} {model_type} n={n_components}")
            
            # Create sorted graph
            G, sort_info = create_sorted_hmm_graph(states, transitions)
            
            # Generate plots
            model_name = json_file.stem
            
            # Determine model type from filename
            model_type = None
            if len(filename_parts) >= 3:
                model_type = '_'.join(filename_parts[2:-1]) if len(filename_parts) >= 4 else None
            
            # Network visualization with sorted states (with state frequencies if available)
            network_path = output_dir / f"{model_name}_network_sorted.png"
            title = f"HMM Network (Sorted): {model_name}"
            if state_frequencies:
                title += " - Node size ∝ State frequency"
            
            fig1 = plot_hmm_network(G, title=title, 
                                   save_path=network_path,
                                   state_frequencies=state_frequencies,
                                   model_type=model_type)
            plt.close(fig1)
            
            # Transition heatmap (if enough states)
            if params['n_states'] > 1:
                heatmap_path = output_dir / f"{model_name}_transitions.png"
                fig2 = create_transition_heatmap(G, title=f"Transition Matrix: {model_name}",
                                               save_path=heatmap_path)
                if fig2:
                    plt.close(fig2)
            
            print(f"  ✓ Visualizations saved for {model_name}")
            
        except Exception as e:
            print(f"  ✗ Error processing {json_file.name}: {e}")
    
    print(f"\nAll plots saved to: {output_dir}")

def main():
    """Main function without command line interface."""
    # Set parameters directly here
    input_dir = Path('C:\\Users\\20203080\\OneDrive - TU Eindhoven\\Documents\\Uni\\Thesis\\Scripts\\DeepSPT\\_Data\\Simulated_diffusion_tracks')
    output_dir = output_hmm_models_viz()
    file_pattern = '*.json'
    single_file = None  # Set to Path('your_file.json') to process a single file
    
    # Optional: Set cache directory and dataset name for state frequency scaling
    cache_dir = Path('C:\\Users\\20203080\\OneDrive - TU Eindhoven\\Documents\\Uni\\Thesis\\Scripts\\comparative_analysis')
    dataset_name = 'Cell Lines'  # Change this to match your dataset: 'Cell Lines', 'Leukemia', etc.

    if single_file:
        # Process single file
        if not single_file.exists():
            print(f"Error: File {single_file} does not exist")
            return

        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Processing single file: {single_file}")

        try:
            model_data = load_hmm_json(single_file)
            states, transitions, params = extract_model_info(model_data)
            G = create_hmm_graph(states, transitions)

            # Try to load state frequencies for single file too
            state_frequencies = None
            if cache_dir and dataset_name:
                filename_parts = single_file.stem.split('_')
                if len(filename_parts) >= 4:
                    model_type = '_'.join(filename_parts[2:-1])
                    n_comp_str = filename_parts[-1]
                    if n_comp_str.startswith('n') and n_comp_str[1:].isdigit():
                        n_components = int(n_comp_str[1:])
                        state_frequencies = load_state_frequencies_from_cache(
                            cache_dir, dataset_name, model_type, n_components)

            model_name = single_file.stem
            network_path = output_dir / f"{model_name}_network.png"
            
            # Determine model type from filename
            model_type = None
            filename_parts = single_file.stem.split('_')
            if len(filename_parts) >= 3:
                model_type = '_'.join(filename_parts[2:-1]) if len(filename_parts) >= 4 else None
            
            title = f"HMM Network: {model_name}"
            if state_frequencies:
                title += " - Node size ∝ State frequency"

            fig = plot_hmm_network(G, title=title,
                                    save_path=network_path,
                                    state_frequencies=state_frequencies,
                                    model_type=model_type)
            plt.show()  # Show the plot interactively

        except Exception as e:
            print(f"Error processing {single_file}: {e}")

    else:
        # Process directory
        process_hmm_models(input_dir, output_dir, file_pattern, cache_dir, dataset_name)


if __name__ == '__main__':
    main()
