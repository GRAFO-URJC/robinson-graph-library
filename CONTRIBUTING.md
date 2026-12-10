# Contributing to robinson-graph-library

Thank you for your interest in the library. Bug reports, questions and pull requests are welcome.

## Reporting a bug or asking a question

Open an [issue](https://github.com/GRAFO-URJC/robinson-graph-library/issues) and include:

* the version of the library (`robinson-graph --version`) and of Python;
* a minimal example that reproduces the problem, with the generator, its parameters and the seed;
* what you expected and what happened instead (the full traceback, if there is one).

## Proposing a change

1. Fork the repository and create a branch from `main`.
2. Install the library in editable mode with the test dependencies:

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[test]"
   ```

3. Make your change and add tests in `tests/` for the new behaviour. Every generator or operator must
   produce a dissimilarity that is Robinsonian in its planted order (unless it is meant to perturb it),
   and every random procedure must be reproducible from its seed.
4. Check that the whole test suite passes:

   ```bash
   pytest
   ```

5. Describe the change in `CHANGELOG.md` and open a
   [pull request](https://github.com/GRAFO-URJC/robinson-graph-library/pulls) that explains what it does
   and why.

The tests run automatically on Linux, macOS and Windows for every pull request.

## Releases

Releases are made by the maintainers. Creating a GitHub release publishes the package to PyPI and archives
the version in Zenodo, which gives it a DOI.
