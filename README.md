# Beat the Slime Mould — Railway Entry

A deterministic, city-agnostic railway network generator for the Beat the Slime Mould challenge.

## Method

The entry estimates a service-critical peak set from generic population-grid and peak-geometry statistics. It builds a Delaunay/k-nearest-neighbour candidate graph, creates a minimum-spanning backbone, and adds the loops and express links needed for inferred resilience and detour constraints.

Population coverage is improved with greedy density-weighted branches. A final pruning pass removes redundant track. Out-of-distribution geometry switches to a conservative all-peak connection mode. When the density profile is unusually flat and the estimated connected set is small, omitted peaks are attached as short branches to the existing network rather than left isolated.

The program is deterministic and uses only the supplied population points and density peaks. It does not use city names, stored city networks, location lists, or internet access at runtime.

## Practice result

Average score: **53.6** — all 5 practice cities passed.

- Berlin: 38.6
- Madrid: 53.0
- Seoul: 53.1
- Vienna: 57.5
- Warsaw: 65.9

## Additional robustness checks

The same entry passed 5 additional held-out / morphology checks without a 150-point failure:

- Munich: 71.0
- Milan: 84.3
- Montreal: 111.9
- Warsaw east-west stress: 99.2
- Warsaw radial stress: 120.6

Montreal remains the weakest efficiency case: the conservative fallback avoids missed service peaks but grows more track than the real network. Hidden-city performance is not guaranteed; unusual population geometry, waterways, terrain, or historical alignments remain risks.

## Reproduction

From the challenge kit directory:

```bash
python score.py
```

Dependencies are those supplied by the kit: NumPy, SciPy, and NetworkX.
