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


def is_visible_embree(tri_i, tri_j, mesh_trimesh, epsilon=1e-6):
    """
    Check if line of sight from i to j is unobstructed.
    Uses trimesh ray-triangle intersection testing.
    
    Returns: True if visible (not occluded), False otherwise
    """
    centroid_i = tri_i['centroid']
    centroid_j = tri_j['centroid']

    direction = centroid_j - centroid_i
    distance = np.linalg.norm(direction)
    
    if distance < 1e-10:
        return False
    
    direction_normalized = direction / distance
    
    # Match pseudocode: offset along emitter normal to reduce self-hits
    ray_origin = centroid_i + tri_i['normal'] * epsilon
    
    # Query trimesh: request multiple hits along ray
    try:
        index_tri, index_ray, locations = mesh_trimesh.ray.intersects_id(
            ray_origins=np.array([ray_origin]),
            ray_directions=np.array([direction_normalized]),
            multiple_hits=True,
            return_locations=True
        )

        if len(index_tri) > 0:
            tri_i_idx = tri_i['index']
            tri_j_idx = tri_j['index']

            # Any hit on a third triangle between origin and target blocks visibility
            for k in range(len(index_tri)):
                hit_tri = int(index_tri[k])
                if hit_tri == tri_i_idx or hit_tri == tri_j_idx:
                    continue

                hit_vec = locations[k] - ray_origin
                hit_dist = float(np.dot(hit_vec, direction_normalized))
                if epsilon < hit_dist < (distance - epsilon):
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
    Also computes simplified (no occlusion) for comparison.
    
    Returns: (total_power_accurate, total_power_simplified, vf_array)
    """
    
    # Load mesh
    mesh, triangles_data = load_mesh_and_build_radiosity_data(stl_file, max_triangles)
    
    # Build ray tracing acceleration structure
    print("Building ray tracing acceleration structure...")
    embree_scene = mesh  # Use trimesh's built-in ray tracing
    print(f"  Ray tracing ready (using {type(mesh.ray).__name__})")
    
    # Convert temperatures to Kelvin
    temp_surface_k = temp_surface_c + 273.15
    temp_ambient_k = temp_ambient_c + 273.15
    delta_t4 = temp_surface_k**4 - temp_ambient_k**4
    
    # Compute view factors with occlusion
    total_power_accurate = 0.0
    total_power_simplified = 0.0
    view_factors_to_env = []
    rays_cast = 0
    rays_blocked = 0
    
    start_time = time.time()
    
    for i, tri_i in enumerate(triangles_data):
        if (i + 1) % max(1, len(triangles_data) // 10) == 0:
            print(f"  Progress: {i+1}/{len(triangles_data)}")
        
        sum_view_factors = 0.0
        
        for j, tri_j in enumerate(triangles_data):
            if i == j:
                continue
            
            # Geometric view factor (candidate)
            f_ij = geometric_view_factor(tri_i, tri_j)
            
            if f_ij > 0:
                # Check visibility via Embree
                rays_cast += 1
                if embree_scene and not is_visible_embree(tri_i,
                                                          tri_j,
                                                          embree_scene):
                    rays_blocked += 1
                    continue  # Occluded, don't accumulate
                
                sum_view_factors += f_ij
        
        # View factor to environment (with occlusion)
        f_env = max(0.0, 1.0 - sum_view_factors)
        view_factors_to_env.append(f_env)
        
        # Radiated power from this triangle (accurate - with occlusion)
        q_i_accurate = (emissivity * stefan_boltzmann * tri_i['area'] * 
                        f_env * delta_t4)
        total_power_accurate += q_i_accurate
        
        # Simplified: assume F_env = 1.0 (no occlusion)
        q_i_simplified = (emissivity * stefan_boltzmann * tri_i['area'] * 
                         1.0 * delta_t4)
        total_power_simplified += q_i_simplified
    
    elapsed = time.time() - start_time
    
    # Summary statistics
    vf_array = np.array(view_factors_to_env)
    
    return total_power_accurate, total_power_simplified, vf_array, mesh.area, elapsed, rays_cast, rays_blocked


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
    
    print(f"\nRadiosity Calculation:")
    print(f"  Surface temperature: {args.temp_surface:.1f}°C ({args.temp_surface + 273.15:.1f}K)")
    print(f"  Ambient temperature: {args.ambient:.2f}°C ({args.ambient + 273.15:.2f}K)")
    print(f"  Emissivity: {args.emissivity:.3f}\n")
    
    power_accurate, power_simplified, vf_array, mesh_area, elapsed, rays_cast, rays_blocked = calculate_radiosity(
        args.stl_file,
        args.temp_surface,
        args.emissivity,
        temp_ambient_c=args.ambient,
        max_triangles=args.max_triangles
    )
    
    # Format output
    print("\n" + "="*70)
    print("With Geometric Radiosity (Accurate):")
    print(f"  Total net radiated power: {power_accurate:.4f} W")
    print(f"  Power density: {power_accurate / mesh_area:.2f} W/m²")
    print(f"  Min view factor: {vf_array.min():.4f}")
    print(f"  Max view factor: {vf_array.max():.4f}")
    
    print("\nSimplified (View Factor = 1.0):")
    print(f"  Total net radiated power: {power_simplified:.4f} W")
    print(f"  Power density: {power_simplified / mesh_area:.2f} W/m²")
    
    print("\nComparison:")
    diff = power_simplified - power_accurate
    percent_diff = (diff / power_accurate) * 100
    ratio = power_simplified / power_accurate
    avg_vf = vf_array.mean()
    print(f"  Difference: {diff:.4f} W ({percent_diff:.2f}%)")
    print(f"  Ratio (Simplified/Accurate): {ratio:.4f}")
    print(f"  Effective average view factor: {avg_vf:.4f}")
    print(f"  Rays cast: {rays_cast}, blocked: {rays_blocked}")
    print("="*70)
    print(f"\nElapsed time: {elapsed:.2f}s")


if __name__ == '__main__':
    main()
