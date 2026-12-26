# LaTeX source of the pilot paper

- `main.tex`: the paper (REVTeX 4.2, two columns)
- `references.bib`: the 52 references, all cited in the text
- `figures/`: made by `scripts/make_pilot_figures.py`

To build it, upload this folder to Overleaf and press Recompile, or run `latexmk -pdf main.tex`.
GitHub also builds the PDF after each change (Actions tab, workflow "paper").

Before submission: write the statement on the use of AI in `main.tex` (search for `TO DO`).
