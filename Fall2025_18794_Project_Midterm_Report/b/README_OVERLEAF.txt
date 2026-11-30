B CONTRIBUTION: SECTIONS 3.1 AND 4.2 ONLY

Upload the b/ folder to the root of the existing Overleaf project, preserving paths.
No preamble changes, extra sections, or appendix are needed.

SECTION 3.1
Replace the complete old "Implemented causal pipeline and baselines" subsection,
including its subsection heading, pipeline figure, and M1 task card, up to (but not
including) "Interaction state machine and mesh control", with:

\input{b/methods.tex}

The new file includes the subsection heading, preserved label sec:baseline,
completed methods, dataset split, training/selection protocol, and the pipeline figure.

SECTION 4.2
Replace the complete old "Recognition and continuous events (not yet evaluated)"
subsection, including the heading, placeholder tables, and R2 task card, up to
(but not including) "System timing and task completion", with:

\input{b/results.tex}

The file includes the heading, preserved sec:recognition/tab:recognition/tab:events
labels, result tables, seed-42 confusion matrices, timing, two failure analyses,
and limitations. Do not leave the old headings or tables alongside these inputs.

Remove any previously added inputs for b/intro.tex, b/data_protocol.tex,
b/evidence_note.tex, b/discussion.tex, or b/appendix.tex. They are not part of this
scoped delivery. Other sections remain the responsibility of their owners/integrator.
An existing float package can remain, but this module no longer requires it.
Use the project's existing XeLaTeX compiler and booktabs/graphicx packages.
