# reticore

**reticore** ("reticular core") is a small, MIT-licensed Python library with the
building blocks that framework-catalysis tools share: reading and checking
structures, finding metal anchoring sites, placing metals and adsorbates,
enumerating spin states, writing VASP, Quantum ESPRESSO, CP2K, ORCA and
Gaussian inputs, parsing their outputs, computational hydrogen electrode (CHE)
thermochemistry, carving capped clusters from periodic cells, and bundling
many jobs for a cluster.

It is a library, not an application: tools built on top of it supply the
science-specific workflow and reuse everything here.

```{toctree}
:maxdepth: 2
:caption: Getting started

installation
quickstart
```

```{toctree}
:maxdepth: 2
:caption: User guide

guide/structures
guide/sites
guide/dft
guide/thermochemistry
guide/clusters
guide/jobs
guide/interfaces
guide/ml
```

```{toctree}
:maxdepth: 1
:caption: Tutorials

tutorials/01-site-to-inputs
tutorials/02-cluster-convergence
tutorials/03-bundle-and-collect
tutorials/04-free-energy-diagram
```

```{toctree}
:maxdepth: 1
:caption: Reference

api/index
cli
faq
changelog
```
