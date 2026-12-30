# Beat the Slime Mould — Railway Entry

A deterministic, city-agnostic railway network generator for the Beat the Slime Mould challenge.

## Method

The entry estimates the number of service-critical density peaks from generic population-grid and peak-geometry statistics, then selects the densest peaks as its connected terminal set. It builds a Delaunay/k-nearest-neighbour candidate graph, forms a minimum-spanning backbone, and adds only the redundancy and express links needed to meet geometry-derived resilience and detour targets.

Population coverage is improved with greedy density-weighted branch placement. A final edge-pruning pass removes redundant track while preserving the inferred coverage, detour, and single-break isolation limits.

The program is deterministic and uses only the supplied population points and density peaks. It does not use city names, stored city networks, location lists, or internet access at runtime.

## Reproduction

From the challenge kit directory:

```bash
python score.py
```

Dependencies are those supplied by the kit: NumPy, SciPy, and NetworkX.

## Practice result

Average score: **54.1**

- Berlin: 38.9
- Madrid: 52.9
- Seoul: 53.2
- Vienna: 57.5
- Warsaw: 68.2
