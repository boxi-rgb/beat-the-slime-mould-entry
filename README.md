# Beat the Slime Mould — Railway Entry

A deterministic, city-agnostic railway network generator for the Beat the Slime Mould challenge.

## Method

A deterministic regression over population-grid geometry estimates coverage, detour, cut-off and service-critical peak targets, with out-of-distribution guards that switch to conservative all-peak connectivity when the geometry falls outside the practice range. The coverage target is floored by local density (density-floor slope 0.0734).

The backbone is built on a Delaunay / 16-nearest-neighbour candidate graph (widened from 12-NN), adding only the loops and express links needed for the inferred resilience and detour constraints. Greedy density-weighted branches — perpendicular-foot spurs and three-row strips — then improve population coverage before a final pruning pass. When the density profile is unusually flat and the estimated connected set is small, omitted peaks are attached as short branches instead of left isolated.

The program is deterministic and uses only supplied population points and density peaks. It does not use city names, stored city networks, location lists, or internet access at runtime.

## Practice result

Average score: **51.9** — all 5 practice cities passed (real railway = 100, slime mould = 129.5).

| City | Score |
|---|---:|
| Berlin | 37.1 |
| Madrid | 51.4 |
| Seoul | 50.9 |
| Vienna | 55.2 |
| Warsaw | 65.1 |

Measured generation times on the submission machine: Berlin 124 s, Madrid 147 s, Seoul 333 s, Vienna 78 s, Warsaw 29 s (all within the 10-minute per-city limit).

## Recent changes

- Density-floor slope lowered from 0.080 to 0.0734, cutting Seoul from 53.1 to 50.9 while keeping its coverage margin positive.
- Backbone candidate graph widened from 12-NN to 16-NN, cutting Berlin from 37.2 to 37.1.
- Together these took the practice average from 52.4 to 51.9 with all five cities still beaten.

## Likely failure

Cities whose served-peak count or coverage target is not predictable from population geometry, or where rivers, terrain and historical alignments make straight-line links unrealistic; conservative fallbacks can overbuild there.

## Reproduction

From the challenge kit directory:

```bash
python score.py
```

Dependencies are those supplied by the kit: NumPy, SciPy, and NetworkX.
