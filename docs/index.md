# reticore

**reticore** ("reticular core") is a small, free and open-source Python library
(released under the MIT License, a permissive software licence) with the
building blocks that framework-catalysis tools share: reading and checking
structures, finding metal anchoring sites, placing metals and adsorbates,
enumerating spin states, writing VASP, Quantum ESPRESSO, CP2K, ORCA and
Gaussian inputs, parsing their outputs, computational hydrogen electrode (CHE)
thermochemistry, carving capped clusters from periodic cells, and bundling
many jobs for a cluster.

It is a library, not an application: tools built on top of it supply the
science-specific workflow and reuse everything here.

## Getting started

- [Installation](installation.md)
- [Ten-minute quickstart](quickstart.md)

## User guide

- [Structures, validation and provenance](guide/structures.md)
- [Sites, metals, adsorbates and spin](guide/sites.md)
- [Periodic DFT inputs, parsing and ML relaxation](guide/dft.md)
- [Thermochemistry (computational hydrogen electrode)](guide/thermochemistry.md)
- [Clusters and molecular codes](guide/clusters.md)
- [Bundling jobs for a cluster](guide/jobs.md)
- [2D interfaces (coincidence lattices)](guide/interfaces.md)
- [Machine learning](guide/ml.md)

## Tutorials

- [Tutorial 1: from a framework to spin-resolved DFT inputs](tutorials/01-site-to-inputs.md)
- [Tutorial 2: carving clusters and testing size convergence](tutorials/02-cluster-convergence.md)
- [Tutorial 3: bundle jobs for a cluster and collect the results](tutorials/03-bundle-and-collect.md)
- [Tutorial 4: free-energy diagrams and limiting potentials](tutorials/04-free-energy-diagram.md)

## Reference

- [API reference](api/index.md)
- [Command line](cli.md)
- [FAQ](faq.md)
- [Changelog](changelog.md)
