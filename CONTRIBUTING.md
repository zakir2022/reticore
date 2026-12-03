# Contributing

Bug reports and pull requests are welcome.

1. Fork and clone, then `pip install -e ".[dev]"`.
2. Add a test for any change in behaviour under `tests/`.
3. Run `ruff check src tests`, `ruff format src tests` and
   `pytest -q --doctest-modules src tests`.
4. Describe the change in `CHANGELOG.md` under "Unreleased".

reticore is a shared core: keep its public functions stable. If a change
would break a signature, add a keyword argument with a default instead, or
deprecate the old behaviour for one minor release first.
