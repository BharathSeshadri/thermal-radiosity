# Thermal Radiosity Ground Truth

Triangle-based radiosity calculation with Embree ray tracing for physically accurate occlusion checking.

## Overview

This repository contains implementations for computing radiated thermal power from 3D geometry using:
- **Geometric view factors**: Computing visibility between triangle pairs
- **Embree ray tracing**: Fast BVH-accelerated occlusion checking
- **Stefan-Boltzmann radiation law**: Converting temperature to radiated power

## Key Methods

### Core Algorithm

For each emitter triangle i:
1. Compute geometric view factor F_ij to each receiver triangle j (without occlusion)
2. Cast ray from centroid of i to centroid of j using Embree
3. If ray NOT blocked, accumulate F_ij; otherwise, set to 0
4. Compute F_env = 1 - Σ(F_ij) (view factor to environment)
5. Calculate radiated power: Q_i = ε·σ·A_i·F_env·(T⁴ - T_amb⁴)

### Physics Constants

- Stefan-Boltzmann constant: σ = 5.670374419×10⁻⁸ W/(m²·K⁴)
- Temperature conversion: T(K) = T(°C) + 273.15

## Usage

```bash
python calculate_bunny_heat_radiosity_triangles_embree.py \
    bunny_heat.stl \
    127 \                           # Surface temperature (°C)
    0.9 \                           # Emissivity
    --ambient -273.15 \             # Ambient temperature (°C)
    --max-triangles 200             # Optional: limit for testing
```

## Dependencies

```
numpy
numpy-stl
scipy
trimesh
pyembree
embreex
matplotlib
pandas
```

## Results Example

For 200-triangle bunny at 400K (127°C) with emissivity 0.9:

```
Total net radiated power: 332.43 W
Average view factor: 0.9888
Min view factor: 0.8573
Max view factor: 1.0000
Rays cast: 940
Rays blocked: 80
Elapsed: 0.71s
```

## Files

- `calculate_bunny_heat_radiosity_triangles_embree.py`: Main radiosity solver
- `plot_mesh.py`: 3D mesh visualization
- `simplify_mesh.py`: Mesh decimation utility

## Performance

- **Complexity**: O(N²) triangle pairs with O(log N) Embree ray queries
- **5000 triangles**: ~10-30 minutes execution time
- **Embree speedup**: ~262× vs. brute-force (ray-triangle intersection acceleration)

## Ground Truth Validation

The Embree-based approach with occlusion checking provides physically accurate results:
- Binary visibility (ray either hits or doesn't)
- Proper handling of self-occlusion between geometry
- Accurate environment view factor computation

## References

- Intel Embree: High-performance ray tracing engine
- Stefan-Boltzmann Law: Radiative heat transfer theory
- View Factor Calculation: Geometric radiosity methods
