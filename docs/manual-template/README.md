# Manual template for tools built on reticore

Copy this folder to `docs/` in a new tool, replace `TOOLNAME` / `toolname`
everywhere, and fill in each page. A tool's manual counts as finished when
every page below has real content:

| Page | Must contain |
| --- | --- |
| `index.md` | one-paragraph summary, what is new compared with prior tools, citation |
| `installation.md` | pip and conda steps, optional extras, external programs |
| `quickstart.md` | a 10-minute walk-through that runs on a laptop |
| `tutorials/` | three or more tutorials (MyST markdown or notebooks) that run on a laptop |
| `worked-example.md` | reproduces one figure of the paper end to end |
| `api.md` | autosummary of the public modules |
| `faq.md` | common failures and how to fix them |

`conf.py` uses the same theme and extensions as the reticore manual, so all
manuals look alike. Read the Docs builds a PDF too (`formats: [pdf]` in
`.readthedocs.yaml`); attach it to each Zenodo release.
