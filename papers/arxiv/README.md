# arXiv paper

*One Brain, Many Worlds: BIB-3, a Backpropagation-Free Brain Architecture for Organismic AI.*
Vihaan Agrawal, UnikAI Lab.

| File | What it is |
|---|---|
| `main.tex` | The paper source |
| `refs.bib` | The bibliography |
| `main.bbl` | The compiled bibliography, which arXiv needs alongside the source |
| `main.pdf` | The built paper, for reading |

## Build

Any LaTeX distribution works. With [Tectonic](https://tectonic-typesetting.github.io):

```bash
tectonic --keep-intermediates main.tex
```

With TeX Live or MiKTeX: `pdflatex main`, `bibtex main`, then `pdflatex main` twice.

## Before submitting

- **References.** Every entry in `refs.bib` was checked on 2 December 2026 against Crossref, the
  publishers' pages, PMLR, JMLR, NeurIPS, ICLR and arXiv; journal entries carry their DOIs. Ten
  entries were added on 11 December 2026 (double Q-learning, experience replay, layer normalisation,
  Adafactor, echo-state networks, MPPI, Retrace, IMPALA, Dyna and sleep reactivation); check them the
  same way before submitting. `main.bbl` was updated by hand to match; rebuilding regenerates it.
- **Category.** Suggested primary: `cs.NE` (Neural and Evolutionary Computing); cross-list `cs.LG` and
  `q-bio.NC`.
- **Upload** `main.tex`, `refs.bib` and `main.bbl` together.
- **Numbers** come from `reports/stage4_b30cf1d.jsonl`, `reports/stage4.jsonl`, `reports/sealed.jsonl` and
  `reports/phase3_scaling.jsonl`; if the brain changes, rebuild the tables from those files.
