# arXiv paper

*One Brain, Many Worlds: BIB-3, a Backpropagation-Free Brain Architecture for Organismic AI.*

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

- **Author.** arXiv requires at least one named person as author; the `\author` line now reads
  "UnikAI Lab". Add the authors' names and affiliation.
- **References.** Every entry in `refs.bib` was written from memory of the published works. Check each
  one against its source (titles, venues, years, page numbers) before submission.
- **Category.** Suggested primary: `cs.NE` (Neural and Evolutionary Computing); cross-list `cs.LG` and
  `q-bio.NC`.
- **Upload** `main.tex`, `refs.bib` and `main.bbl` together.
- **Numbers** come from `reports/stage4_b30cf1d.jsonl`, `reports/stage4.jsonl`, `reports/sealed.jsonl` and
  `reports/phase3_scaling.jsonl`; if the brain changes, rebuild the tables from those files.
