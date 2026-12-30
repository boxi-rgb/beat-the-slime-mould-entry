# Beat the slime mould — entry

`entry.py` designs a railway from population alone:
`python entry.py city.json network.json`

## Method

1. Estimate how strict the hidden real railway is likely to be (people near
   track, detour, cut-off share) from population size, concentration and
   spread, and set targets with a safety margin.
2. Build two starting networks: greedy long straight corridors chosen by
   uncovered population per km, unioned with the Gabriel graph of the peaks;
   and a Delaunay graph over peaks plus dense-area centres, pruned by
   coverage loss per km under detour / bridge constraints.
3. Improve each by deterministic local search (remove / add / bend / move /
   insert / shortcut), minimising track length plus steep penalties for
   missing the targets, and keep the better objective.

Deterministic fixed step counts, no randomness, no internet, no stored
networks or place lists. Only numpy and scipy.

## Practice scores

Independent reimplementation of the published scoring rules (the kit scorer
was not executed): Berlin 50.1, Madrid 73.6, Seoul 82.4, Vienna 76.1,
Warsaw 115.2, average 79.5. Real railway = 100.
