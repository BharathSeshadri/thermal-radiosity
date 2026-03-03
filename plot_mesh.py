#!/usr/bin/env python3
"""
Visualize 3D mesh using pyvista.
"""

import sys
import argparse

try:
    import pyvista as pv
except ImportError:
    print("Error: pyvista not installed. Install with: pip install pyvista")
    sys.exit(1)

import trimesh


def plot_mesh(stl_file, output_png=None, title="Mesh Visualization"):
    """
    Load and visualize 3D mesh.
    
    Args:
        stl_file: Path to STL file
        output_png: Optional path to save screenshot
        title: Plot title
    """
    
    print(f"Loading mesh: {stl_file}")
    mesh = pv.read(stl_file)
    
    # Get mesh info
    tm = trimesh.load(stl_file)
    num_triangles = len(tm.triangles)
    
    print(f"Mesh statistics:")
    print(f"  Triangles: {num_triangles}")
    print(f"  Vertices: {mesh.n_points}")
    print(f"  Bounds: {mesh.bounds}")
    
    # Create plotter
    plotter = pv.Plotter(off_screen=output_png is not None, window_size=(1200, 1200))
    
    # Add mesh with visible edges
    plotter.add_mesh(mesh, color='tan', edge_color='black', line_width=0.5, show_edges=True)
    
    # Configure view
    plotter.view_isometric()
    plotter.add_title(f"{title}\n{num_triangles} triangles")
    
    # Save or show
    if output_png:
        print(f"Saving screenshot to: {output_png}")
        plotter.screenshot(output_png)
        print("Done!")
    else:
        print("Displaying mesh (close window to exit)...")
        plotter.show()


def main():
    parser = argparse.ArgumentParser(description='Visualize STL mesh')
    parser.add_argument('stl_file', help='STL file to visualize')
    parser.add_argument('--save', help='Save screenshot to PNG file')
    
    args = parser.parse_args()
    
    output_png = args.save or "mesh_visualization.png"
    plot_mesh(args.stl_file, output_png=output_png)


if __name__ == '__main__':
    main()
