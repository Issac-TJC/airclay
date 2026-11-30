# AirClay final report

- `main.tex` is the English report skeleton. It uses the `style.sty` and team author block from the midterm report.
- `temp.tex` is the standalone team planning document. Compile it as a separate entry point.
- `references.bib` is ready for references when the report text is added.

In Overleaf, choose **New Project → Upload Project** and import the ZIP. In **Settings → Compiler**, select **XeLaTeX** and set the main document to `main.tex` for the report or `temp.tex` for the team plan.

For a local build, run `latexmk -xelatex main.tex` or `latexmk -xelatex temp.tex` from this directory. Both entry points also compile with Tectonic.
