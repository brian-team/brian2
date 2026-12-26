# Contributing to Brian2

Thank you for considering a contribution to Brian2! Contributions of all
kinds are welcome: bug reports, bug fixes, new features, documentation
improvements, examples, and help answering questions on the
[Brian discourse forum](https://brian.discourse.group).

This file is a short overview of how to get involved. Detailed guidelines
are in the [developer's guide](docs_sphinx/developer/index.rst); in
particular, see:

- [Development workflow](docs_sphinx/developer/guidelines/workflow.rst)
- [Testing](docs_sphinx/developer/guidelines/testing.rst)
- [Coding conventions](docs_sphinx/developer/guidelines/style.rst)
- [Documentation](docs_sphinx/developer/guidelines/documentation.rst)
- [Code of Conduct](CODE_OF_CONDUCT.md)

## Reporting bugs

Please open an issue in the [issue tracker](https://github.com/brian-team/brian2/issues/new/choose)
and include:

- a minimal, runnable script that reproduces the problem,
- what you expected to happen and what happened instead,
- the full error message (if any), including warnings,
- your Brian2 version (`python -c "import brian2; print(brian2.__version__)"`),
  Python/NumPy/Cython versions, your operating system, and the code generation
  target in use (`prefs.codegen.target`).

If the problem only occurs with the Cython target, please also check whether
it persists with `prefs.codegen.target = 'numpy'`; this often makes it easier
to tell a Brian issue apart from a Cython/compiler issue.

Questions that are not bug reports are welcome on the
[Brian discourse forum](https://brian.discourse.group).

## Suggesting features

Open an issue first and describe the use case, the proposed syntax or API,
and alternatives you have considered. This gives maintainers and other users
a chance to discuss the design before a pull request is written.

## Working on a fix or feature

1. Fork the repository and create a branch from `master`.
2. Install Brian in editable mode with the test dependencies:
   `pip install -e ".[test]"`
3. Write a regression test for a bug fix, or tests for a new feature, and
   make sure it fails before your change if appropriate.
4. Run the relevant tests (see the [testing guide](docs_sphinx/developer/guidelines/testing.rst)),
   for example:

   ```bash
   pytest brian2/tests/test_stateupdaters.py
   python -c "import brian2; brian2.test('numpy')"
   ```

5. If you change documentation, build the docs and check for warnings (see
   the [documentation guide](docs_sphinx/developer/guidelines/documentation.rst)).
6. Format code with `ruff`/`pre-commit`; the repository's `.pre-commit-config.yaml`
   and the [coding conventions](docs_sphinx/developer/guidelines/style.rst)
   describe the setup.
7. Open a pull request against `master` with a short description of the
   problem, the fix, and the tests you ran.

Small, focused pull requests are easier to review than large ones covering
several unrelated changes. If you are unsure where to start, look for issues
labeled [`good first issue`](https://github.com/brian-team/brian2/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
or discuss an idea on the forum or in an issue.

## AI-assisted contributions

Please follow the general rules above: you are responsible for the
correctness of your changes, for running the tests, and for being able to
explain the code you submit. Disclose substantial AI assistance in the pull
request description.
