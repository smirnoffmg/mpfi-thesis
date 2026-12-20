LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error
FINAL   := nir3/01 — Финал
SUFFIX  := Смирнов М.Г._ДС_НИР 3_финал

.PHONY: all pdf report clean

all: pdf report

report:
	uv run --no-project --with python-docx python -I scripts/nir3_report_docx.py

# Copies run on every build: the submission folder once kept a stale PDF when copying was manual.
pdf:
	cd thesis && for d in main appendix_g artifacts; do \
	  $(LATEXMK) $$d.tex >/dev/null || { tail -20 $$d.log; exit 1; }; \
	done
	cd thesis/slides && latexmk -xelatex -interaction=nonstopmode -halt-on-error nir3_slides.tex >/dev/null || { tail -20 nir3_slides.log; exit 1; }
	cp thesis/slides/nir3_slides.pdf "$(FINAL)/MPFI_презентация_$(SUFFIX).pdf"
	cp thesis/main.pdf "$(FINAL)/MPFI_главы 1–2 ВКР_$(SUFFIX).pdf"
	cp thesis/appendix_g.pdf "$(FINAL)/MPFI_данные эксперимента_$(SUFFIX).pdf"
	cp thesis/artifacts.pdf "$(FINAL)/MPFI_артефакты исследования_$(SUFFIX).pdf"
	cd thesis && pandoc structure.md -o "../$(FINAL)/MPFI_структура ВКР_$(SUFFIX).docx"

clean:
	cd thesis && latexmk -C main.tex appendix_g.tex artifacts.tex
	cd thesis/slides && latexmk -C nir3_slides.tex
