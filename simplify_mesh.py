#!/usr/bin/env python3
"""
Simplify high-resolution STL mesh using pyvista decimation.
Reduces triangle count for faster radiosity calculations.
"""

import sys
import argparse

try:
    import pyvista as pv
except ImportError:
    print("Error: pyvista not installed. Install with: pip install pyvista")
    sys.exit(1)

import trimesh


def simplify_mesh(input_stl, output_stl, target_triangles=5000):
    """
    Load STL, reduce to target triangle count, save simplified mesh.
    
    Args:
        input_stl: Path to input STL file
        output_stl: Path to output STL file
        target_triangles: Target triangle count (default: 5000)
    """
    
    print(f"Loading mesh: {input_stl}")
    mesh = pv.read(input_stl)
    
    original_triangles = mesh.n_cells
    print(f"Original mesh: {original_triangles} triangles")
    
    # Calculate target reduction ratio
    target_ratio = target_triangles / original_triangles
    
    print(f"Target: {target_triangles} triangles (reduction ratio: {target_ratio:.3f})")
    
    # Decimate mesh
    print("Decimating...")
    simplified = mesh.decimate(target_reduction=1.0 - target_ratio)
    
    simplified_triangles = simplified.n_cells
    print(f"Simplified mesh: {simplified_triangles} triangles")
    print(f"Reduction: {100*(1 - simplified_triangles/original_triangles):.1f}%")
    
    # Save simplified mesh
    print(f"Saving to: {output_stl}")
    simplified.save(output_stl)
    
    # Verify with trimesh
    tm = trimesh.load(output_stl)
    print(f"Verification: {len(tm.triangles)} triangles in saved file")
    
    return simplified


def main():
    parser = argparse.ArgumentParser(description='Simplify STL mesh to target triangle count')
    parser.add_argument('input_stl', help='Input STL file')
    parser.add_argument('--output', default='bunny_heat_simplified.stl',
                       help='Output STL file (default: bunny_heat_simplified.stl)')
    parser.add_argument('--target', type=int, default=5000,
                       help='Target triangle count (default: 5000)')
    
    args = parser.parse_args()
    
    simplify_mesh(args.input_stl, args.output, args.target)


if __name__ == '__main__':
    main()
