# make          main.pdf, redrawing the figures first when scripts/render_model_cards.py or figures.py changed
# make figures  redraw paper/figures/*.pdf (and *.png)
# make arxiv    arxiv.tar.gz: the source arXiv compiles, with the .bbl (arXiv does not run BibTeX)
# make clean    remove LaTeX by-products, main.pdf and the tarball
#
# acl.sty and acl_natbib.bst: github.com/acl-org/acl-style-files at d5adc823ff0f80f98c80405ca0ab66c68e684409

FIGURES = figures/fig-masking.pdf figures/fig-benchmarks.pdf
PYTHON_FIG = uv run --no-project --with matplotlib python3

main.pdf: main.tex references.bib acl.sty acl_natbib.bst $(FIGURES)
	latexmk -pdf -halt-on-error -interaction=nonstopmode main.tex

# one run of figures.py draws both; the second rides on the first (macOS make 3.81 has no grouped targets)
figures/fig-masking.pdf: figures.py ../scripts/render_model_cards.py
	cd .. && $(PYTHON_FIG) paper/figures.py
figures/fig-benchmarks.pdf: figures/fig-masking.pdf

figures:
	cd .. && $(PYTHON_FIG) paper/figures.py

arxiv.tar.gz: main.pdf
	COPYFILE_DISABLE=1 tar -czf $@ main.tex main.bbl references.bib acl.sty acl_natbib.bst $(FIGURES)

arxiv: arxiv.tar.gz

clean:
	latexmk -C main.tex
	rm -f main.bbl arxiv.tar.gz

.PHONY: figures arxiv clean
