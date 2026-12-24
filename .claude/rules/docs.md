---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Documentation

Two tools build one site (`docs/README.md` has the details): mystmd builds the prose and the notebooks from `docs/myst.yml`, and Zensical + mkdocstrings builds the API reference from `mkdocs.yml` into `/reference/`. `scripts/build_docs.py` (`uv run poe docs`) builds both, assembles them into `public/` and fails on any broken link; the `docs` job in CI runs it on every PR, and `pages.yml` deploys on every push to `main`.

- **API pages** (`docs/api/*.md`) list members explicitly, organised by layer; prose pages are `index.md`, `vision.md`, `architecture.md`, `agents.md`, `capabilities.md`, `docs/design/` and the tutorial contents `docs/notebooks/tutorials.md`, each listed in the `toc` of `docs/myst.yml` with its nav title.
- **Links from prose into the API** use `[name](xref:api#gaussx.name)` for an object and the deployed URL (`https://jejjohnson.github.io/gaussx/reference/operators/`) for a page. A relative link into `docs/api/` publishes the Markdown source as a download, and the build fails on it.
- **MyST syntax** in prose pages: `:::{note}`, not MkDocs' `!!! note`, which renders as plain text.
- **Notebooks** live in `docs/notebooks/` as jupytext percent-format `.py` sources **and** their executed `.ipynb` (both committed; `jupytext --to notebook --execute foo.py -o foo.ipynb`), and listed in the `toc` of `docs/myst.yml` under the part and chapter they cover in `docs/notebooks/tutorials.md`, with the row's number in the nav title. Figures render inline with `plt.show()`: no `savefig`, no committed PNGs. Full standards: `.github/instructions/docs-examples.instructions.md`.
