# Contributing

Thank you for helping. Bug reports, ideas, documentation and code are all welcome.

## Set up

```bash
uv sync --all-extras --group dev
```

```bash
uv run pre-commit install
```

On macOS, XGBoost and LightGBM need OpenMP: `brew install libomp`.

## Before a pull request

```bash
make check
```

This runs the linter, the type checker and the tests. If you changed how a number is computed, also run
`make all` and `make verify`, and update the README and `make paper`.

- **One topic per pull request.** Say what changes for the user, not only what you edited.
- **Every fix comes with a test that fails without it.**
- **Commit messages** follow [Conventional Commits](https://www.conventionalcommits.org):
  `feat:`, `fix:`, `docs:`, `test:`, `chore:`. Add `!` when something people rely on breaks.
- **Results are never edited by hand.** Tables come from `outputs/`.
- **A larger design choice** gets a page in [docs/decisions](docs/decisions/README.md).

## Rules for this project

- **No feature that punishes, selects or tracks students.** See
  [the Model Card](docs/model-card.md#out-of-scope).
- **Never commit student data**, not even anonymised or in a test. Use the simulator.
- **Claims need numbers, and numbers need intervals.** If a method does not help, say so.
- **Demographics are never model inputs.** They are for checking fairness.
- A new dataset needs a licence that allows its use; see [docs/datasets.md](docs/datasets.md).

## Where things are

`src/xai_ed` is the package, `app.py` the API, `web/` the web app (`make web-dev`, `make web-check`),
`ui/` the older dashboard, `tests/` the tests, `docs/` the documentation. The README's "Project Structure" describes every module.
