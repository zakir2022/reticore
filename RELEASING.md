# Releasing reticore

## One-time setup

1. **PyPI:** on pypi.org, add a trusted publisher for the project `reticore`:
   owner `zakir2022`, repository `reticore`, workflow `release.yml`,
   environment `pypi`. In the GitHub repository settings, create the
   environment `pypi` (Settings → Environments).
2. **Zenodo:** sign in at zenodo.org with GitHub and switch on the
   `zakir2022/reticore` repository (Account → GitHub). Each GitHub release then
   gets a DOI, and Zenodo reads the metadata from `CITATION.cff`. Add the
   concept DOI badge to `README.md` after the first release.
3. **Read the Docs:** import the repository at readthedocs.org. The
   configuration is in `.readthedocs.yaml`; PDF builds are switched on.

## Each release

1. Make sure CI on `main` is green.
2. Set the version in `src/reticore/__init__.py` and `CITATION.cff`
   (`version` and `date-released`), and rename `## [Unreleased]` in
   `CHANGELOG.md` to `## [X.Y.Z] - YYYY-MM-DD`.
3. Check: `python scripts/check_release.py vX.Y.Z`.
4. Commit, then tag and push: `git tag -a vX.Y.Z -m "reticore X.Y.Z" && git push origin vX.Y.Z`.

The `Release` workflow checks the versions, builds and tests the wheel,
uploads to PyPI and creates the GitHub release with notes from the
changelog, which also triggers the Zenodo DOI.
