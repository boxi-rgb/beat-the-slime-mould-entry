# Beat the Slime Mould — Railway Entry

A deterministic, city-agnostic railway network generator for the Beat the Slime Mould challenge.

## Method

A deterministic regression over population-grid geometry estimates coverage, detour, cut-off and service-critical peak targets, with out-of-distribution guards that switch to conservative all-peak connectivity when the geometry falls outside the practice range. The coverage target is floored by local density.

Two high-density coverage guards raise the coverage floor to 0.815 for unseen-city shapes the regression tends to under-cover: a flat peak-density profile (10th/90th percentile peak-density ratio above 0.40) combined with dense populated cells (mean top-half cell population above 8,000), or a strongly centre-concentrated large city (peak-density/distance correlation below −0.78 and population above 8 million). Neither guard triggers on the five practice cities, so the practice score is unchanged; they only add coverage where a dense unseen city would otherwise risk missing the people-near test.

The backbone is built on a Delaunay / 16-nearest-neighbour candidate graph, adding only the loops and express links needed for the inferred resilience and detour constraints. Greedy density-weighted branches — perpendicular-foot spurs and three-row strips — then improve population coverage before a final pruning pass. When the density profile is unusually flat and the estimated connected set is small, omitted peaks are attached as short branches instead of left isolated.

The program is deterministic and uses only supplied population points and density peaks. It does not use city names, stored city networks, location lists, or internet access at runtime.

## Practice result

Average score: **50.72** — all 5 practice cities passed (real railway = 100, slime mould = 129.5).

| City | Score |
|---|---:|
| Berlin | 37.2 |
| Madrid | 50.0 |
| Seoul | 48.8 |
| Vienna | 53.8 |
| Warsaw | 63.8 |

Measured generation times on the submission machine: Berlin 161 s, Madrid 156 s, Seoul 345 s, Vienna 107 s, Warsaw 57 s (all within the 10-minute per-city limit).

## Recent changes

- Damping grid widened to (4.00, 8.00, 16.00), cutting Madrid 51.1 to 50.0, Vienna 54.7 to 53.8 and Warsaw 64.3 to 63.8 versus the previous 51.20 entry (average 51.20 to 50.72), with people-near margins maintained.
- Robustness guards added: coverage target floored at 0.815 when the peak-density profile is flat and cells are dense, or when a large city is strongly centre-concentrated. Practice score unchanged at 50.72 (guards do not trigger on practice cities); this trades a little potential track saving on dense unseen cities for a lower risk of missing the people-near test there.

## Likely failure

Cities whose served-peak count or coverage target is not predictable from population geometry, or where rivers, terrain and historical alignments make straight-line links unrealistic; conservative fallbacks can overbuild there.

## Reproduction

From the challenge kit directory:

```bash
python score.py
```

Dependencies are those supplied by the kit: NumPy, SciPy, and NetworkX.
