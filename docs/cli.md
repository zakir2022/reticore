# Command line

```
reticore check FILE...            validate structures (exit code 1 if any has errors)
reticore check --json FILE...     one JSON report per line
reticore sites FILE [--all]       metal anchoring sites as JSON
reticore carve FILE INDEX [-o fragment.xyz] [--shells 3] [--radius R] [--cap H|CH3|none] [--charge Q]
reticore collect BUNDLE           parse all jobs; write results.json and results.csv
```
