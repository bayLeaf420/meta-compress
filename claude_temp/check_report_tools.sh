#!/usr/bin/env bash
# Report which system-level (non-venv) LaTeX and docx tools are installed.
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '\.venv' | paste -sd:)
unset VIRTUAL_ENV PYTHONHOME

echo "== binaries =="
for b in pdflatex xelatex lualatex latexmk bibtex biber kpsewhich tlmgr pandoc soffice libreoffice node npm python3; do
  p=$(command -v "$b") && echo "OK      $b -> $p" || echo "MISSING $b"
done

echo "== LaTeX packages (kpsewhich) =="
for f in amsmath.sty graphicx.sty hyperref.sty booktabs.sty geometry.sty xcolor.sty tikz.sty pgfplots.sty \
         siunitx.sty biblatex.sty natbib.sty cleveref.sty subcaption.sty algorithm2e.sty algorithmicx.sty \
         listings.sty minted.sty fontspec.sty microtype.sty enumitem.sty caption.sty multirow.sty; do
  p=$(kpsewhich "$f" 2>/dev/null) && echo "OK      $f" || echo "MISSING $f"
done

echo "== system python docx modules =="
for m in docx docxtpl openpyxl; do
  /usr/bin/python3 -c "import $m; print('OK      $m', getattr($m, '__version__', ''))" 2>/dev/null || echo "MISSING $m (/usr/bin/python3)"
done

echo "== global node docx module =="
if command -v npm >/dev/null; then
  npm ls -g --depth=0 docx 2>/dev/null | grep -q docx && echo "OK      docx (npm -g)" || echo "MISSING docx (npm -g)"
fi

echo "== pacman texlive / pandoc / libreoffice packages =="
pacman -Q 2>/dev/null | grep -E '^(texlive|pandoc|libreoffice|python-docx|python-openpyxl|nodejs|npm)' || echo "(none matched)"
