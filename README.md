# Beat the Slime Mould — Railway Entry

A deterministic, city-agnostic railway network generator for the Beat the Slime Mould challenge.

## Method

The entry estimates a service-critical peak set from generic population-grid and peak-geometry statistics. It builds a Delaunay/k-nearest-neighbour candidate graph, creates a minimum-spanning backbone, and adds redundancy and express links for inferred resilience and detour constraints.

Population coverage is improved with greedy density-weighted branches. The detour-improvement loop is capped at 18 iterations (down from 30), and the final pruning pass is capped at 12 iterations (down from 25). This retains the measured practice and robustness scores while reducing generation time. Out-of-distribution geometry switches to conservative all-peak connectivity. When the density profile is unusually flat and the estimated connected set is small, omitted peaks are attached as short branches instead of left isolated.

The program is deterministic and uses only supplied population points and density peaks. It does not use city names, stored city networks, location lists, or internet access at runtime.

## Practice result (v38)

Average score: **53.6** — all 5 practice cities passed.

| City | Score | Generation time |
|---|---:|---:|
| Berlin | 38.6 | 49 s |
| Madrid | 53.0 | 45 s |
| Seoul | 53.1 | 150 s |
| Vienna | 57.5 | 31 s |
| Warsaw | 65.9 | 10 s |

Total measured generation time: **289 s**. Scores match v35 exactly. The comparable v35 timing rerun completed Berlin in 93 s and Madrid in 84 s. Its Seoul process was still running after 209 CPU seconds when that baseline timing run was stopped, so no completed v35 Seoul time is claimed.

## Additional robustness checks (v38)

The same code passed 5 additional morphology / held-out checks with no 150-point failure:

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

