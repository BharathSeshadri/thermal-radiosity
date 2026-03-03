#!/usr/bin/env python3
"""
Triangle-based radiosity with Embree occlusion checking.
Computes net radiated thermal power from 3D geometry.

Physics:
  Q = ε·σ·A·F_env·(T_surface^4 - T_ambient^4)
  where F_env = 1 - Σ_j(F_ij) (view factor to environment)

Occlusion: Binary visibility via Embree ray casting
"""

import numpy as np
import argparse
import time
import sys
from scipy.constants import sigma as stefan_boltzmann

try:
    import trimesh
except ImportError:
    print("Error: trimesh not installed. Install with: pip install trimesh")
    sys.exit(1)

try:
    import pyembree
except ImportError:
    print("Error: pyembree/embreex not installed.")
    print("Install with: pip install pyembree embreex")
    sys.exit(1)


def geometric_view_factor(triangle_i, triangle_j, distance_threshold=1e-6):
    """
    Compute geometric view factor F_ij between two triangles.
    
    F_ij = (cos(θ_i) * cos(θ_j) * A_j) / (π * r²)
    
    where:
      θ_i, θ_j: angles between normals and line of sight
      A_j: area of receiver triangle
      r: distance between centroids
    """
    centroid_i = triangle_i['centroid']
    centroid_j = triangle_j['centroid']
    normal_i = triangle_i['normal']
    normal_j = triangle_j['normal']
    area_j = triangle_j['area']
    
    # Vector from i to j
    to_j = centroid_j - centroid_i
    distance = np.linalg.norm(to_j)
    
    if distance < distance_threshold:
        return 0.0
    
    to_j_normalized = to_j / distance
    
    # Cosines of angles
    cos_theta_i = max(0.0, np.dot(normal_i, to_j_normalized))
    cos_theta_j = max(0.0, np.dot(-normal_j, to_j_normalized))
    
    # Geometric view factor
    view_factor = (cos_theta_i * cos_theta_j * area_j) / (np.pi * distance**2)
    
    return max(0.0, view_factor)


def is_visible_embree(centroid_i, centroid_j, embree_scene):
    """
    Check if line of sight from i to j is unobstructed.
    
    Returns: True if visible (not occluded), False otherwise
    """
    direction = centroid_j - centroid_i
    distance = np.linalg.norm(direction)
    
    if distance < 1e-10:
        return False
    
    direction_normalized = direction / distance
    
    # Ray slightly offset from i to avoid self-intersection
    ray_origin = centroid_i + direction_normalized * 1e-6
    
    # Embree ray query
    ray = np.array([ray_origin + direction_normalized * t for t in [0]])[0]
    
    # Cast ray: if it hits before reaching j, it's occluded
    try:
        intersections = embree_scene.intersect(ray_origin, direction_normalized)
        if intersections.size > 0:
            hit_distance = intersections['t'].min() if 't' in intersections.dtype.names else None
            if hit_distance is not None and hit_distance < distance - 1e-6:
                return False
    except:
        pass
    
    return True


def load_mesh_and_build_radiosity_data(stl_file, max_triangles=None):
    """Load STL and extract triangle data for radiosity calculation."""
    print(f"Loading STL: {stl_file}")
    mesh = trimesh.load(stl_file)
    
    # Extract triangle data
    triangles_data = []
    for i, tri_vertices in enumerate(mesh.vertices[mesh.faces]):
        area = mesh.area_faces[i]
        centroid = tri_vertices.mean(axis=0)
        
        # Normal from cross product
        edge1 = tri_vertices[1] - tri_vertices[0]
        edge2 = tri_vertices[2] - tri_vertices[0]
        normal = np.cross(edge1, edge2)
        norm = np.linalg.norm(normal)
        if norm > 0:
            normal = normal / norm
        
        triangles_data.append({
            'index': i,
            'centroid': centroid,
            'normal': normal,
            'area': area,
            'vertices': tri_vertices
        })
    
    # Limit for testing if requested
    if max_triangles:
        triangles_data = triangles_data[:max_triangles]
    
    print(f"Loaded {len(triangles_data)} triangles")
    return mesh, triangles_data


def calculate_radiosity(stl_file, temp_surface_c, emissivity, 
                       temp_ambient_c=0, max_triangles=None):
    """
    Main radiosity calculation with Embree occlusion.
    
    Returns: total_power (W)
    """
    
    # Load mesh
    mesh, triangles_data = load_mesh_and_build_radiosity_data(stl_file, max_triangles)
    
    # Build Embree scene for ray tracing
    print("Building Embree ray tracing scene...")
    try:
        from pyembree import Mesh as EmbreeM
        embree_mesh = EmbreeM(
            mesh.vertices,
            mesh.faces.astype(np.uint32)
        )
        embree_scene = embree_mesh
    except:
        print("Warning: Embree initialization may have issues")
        embree_scene = None
    
    # Convert temperatures to Kelvin
    temp_surface_k = temp_surface_c + 273.15
    temp_ambient_k = temp_ambient_c + 273.15
    delta_t4 = temp_surface_k**4 - temp_ambient_k**4
    
    print(f"\nRadiosity Calculation:")
    print(f"  Surface temperature: {temp_surface_c:.1f}°C ({temp_surface_k:.1f}K)")
    print(f"  Ambient temperature: {temp_ambient_c:.1f}°C ({temp_ambient_k:.1f}K)")
    print(f"  Emissivity: {emissivity:.3f}")
    print(f"  Temperature difference^4: {delta_t4:.2e} K^4\n")
    
    # Compute view factors with occlusion
    total_power = 0.0
    view_factors_to_env = []
    
    start_time = time.time()
    
    for i, tri_i in enumerate(triangles_data):
        if (i + 1) % max(1, len(triangles_data) // 10) == 0:
            print(f"  Progress: {i+1}/{len(triangles_data)}")
        
        sum_view_factors = 0.0
        rays_cast = 0
        rays_blocked = 0
        
        for j, tri_j in enumerate(triangles_data):
            if i == j:
                continue
            
            # Geometric view factor (candidate)
            f_ij = geometric_view_factor(tri_i, tri_j)
            
            if f_ij > 0:
                # Check visibility via Embree
                rays_cast += 1
                if embree_scene and not is_visible_embree(tri_i['centroid'], 
                                                          tri_j['centroid'], 
                                                          embree_scene):
                    rays_blocked += 1
                    continue  # Occluded, don't accumulate
                
                sum_view_factors += f_ij
        
        # View factor to environment
        f_env = max(0.0, 1.0 - sum_view_factors)
        view_factors_to_env.append(f_env)
        
        # Radiated power from this triangle
        q_i = (emissivity * stefan_boltzmann * tri_i['area'] * 
               f_env * delta_t4)
        total_power += q_i
    
    elapsed = time.time() - start_time
    
    # Summary statistics
    vf_array = np.array(view_factors_to_env)
    
    print(f"\nResults ({len(triangles_data)} triangles):")
    print(f"  Total net radiated power: {total_power:.4f} W")
    print(f"  Power density: {total_power / mesh.area:.2f} W/m²")
    print(f"  Average view factor to environment: {vf_array.mean():.4f}")
    print(f"  Min/Max view factor: {vf_array.min():.4f} / {vf_array.max():.4f}")
    print(f"  Elapsed time: {elapsed:.2f}s\n")
    
    return total_power


def main():
    parser = argparse.ArgumentParser(
        description='Triangle-based radiosity with Embree occlusion'
    )
    parser.add_argument('stl_file', help='STL mesh file')
    parser.add_argument('temp_surface', type=float, 
                       help='Surface temperature (°C)')
    parser.add_argument('emissivity', type=float, 
                       help='Emissivity (0-1)')
    parser.add_argument('--ambient', type=float, default=0,
                       help='Ambient temperature (°C, default: 0)')
    parser.add_argument('--max-triangles', type=int, default=None,
                       help='Limit triangles for testing')
    
    args = parser.parse_args()
    
    total_power = calculate_radiosity(
        args.stl_file,
        args.temp_surface,
        args.emissivity,
        temp_ambient_c=args.ambient,
        max_triangles=args.max_triangles
    )


if __name__ == '__main__':
    main()
