# Changelog

## 0.1.0 (2026-12-10)

First public version.

- Generators: `linear`, `ultrametric` (adjacent merges), `center-strict`, `center-general`, `merge` and `merge-ties`
  (merge whose cross-block cells tie with their larger neighbour with probability `tie_prob`).
- Perturbation operator with exact density and uniform non-zero integer noise. A positive density always
  perturbs at least one pair, `max(1, floor(density * n(n-1)/2))`, so that small instances with a low density
  are not left unchanged.
- Merge parameter `cross_scale` to link the two blocks more weakly (0 disconnects the similarity graph).
- Interpolation operator (`interpolate_dissimilarities`, `interpolate`): convex combination of two Robinson
  spaces with the same planted order, e.g. to move continuously away from a linear space.
- Seriation-error evaluation (`is_robinson`, `seriation_errors`, `total_errors`, ...) and `describe`.
- `similarity_connected` and `similarity_connectivity` (connectivity of the similarity graph `max(d) - d`).
- Edge-list (`.txt` + `.meta.json`) and JSON formats.
- Heatmap plotting (`plot_matrix`, `plot_comparison`, `plot_perturbation`).
- Reproducible benchmark generation with manifest (`generate_benchmark`).
- Command-line interface `robinson-graph`.
