# Report (Springer LNCS)

```
report/
  main.tex            preamble, title, abstract, \input of every section, bibliography
  sections/           one file per section, so people can write in parallel without conflicts
    01_introduction.tex   02_related_work.tex   03_method.tex   04_setup.tex
    05_results.tex        06_limitations.tex     07_conclusion.tex
  figures/            images used by the report (architecture.png, later result figures)
  references.bib      BibTeX entries (verify each against the publisher version)
```

## Build

TeXstudio: open `main.tex`, Build and View (F5). Needs pdfLaTeX then BibTeX; `latexmk -pdf main.tex` does both.
Do not change margins or font sizes of the LNCS class.

## Rules

- `\todo{...}` prints red text in the PDF. Remove every one before submission (search for `todo`).
- Every number in the report comes from `runs/*/results.json` via `python -m experiments.aggregate`.
- Do not claim a difference smaller than the variance between seeds. Label single-seed rows as single runs.
- Add each reference to `references.bib` and check its details before citing it.
- State AI assistance in the disclosure at the end of `main.tex`.

## Suggested owners

| File | Needs |
|---|---|
| 01, 02 | reading the closest papers in full (see the `\todo` in 02) |
| 03 | check against the code in `segmentation_models_pytorch/decoders/bcdf_segformer/` |
| 04 | the data inspection output (`experiments.check_data`) and the final training settings |
| 05, 06, 07 | final results only |
