<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tuttlelm/NMRawr/main/docs/images/nmrawr_wordmark_dark.png">
  <img src="https://raw.githubusercontent.com/tuttlelm/NMRawr/main/docs/images/nmrawr_wordmark.png" alt="NMRawr" width="320">
</picture>
</h1>

Comparison of NMR peak lists — assigned chemical shift perturbations (CSP) and assignment-free
chemical shift distances (CSD) — and, in later phases, automatic tracking of peaks through
titration and temperature series of 2D spectra, with a GUI.

Early development: phase 0 (the analysis library ported from the CSD notebooks) is done and
phase 1 (spectra and peak picking) is in progress; the plan and decisions are in
[docs/PLAN.md](https://github.com/tuttlelm/NMRawr/blob/main/docs/PLAN.md). The earlier scripts
and notebooks are kept unchanged in
[old_scripts/](https://github.com/tuttlelm/NMRawr/tree/main/old_scripts). The development
versions on PyPI are snapshots, not releases; install from the
[repository](https://github.com/tuttlelm/NMRawr) for now.

## Install (development)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
```

## Spectrum viewer (prototype)

The viewer needs the `gui` extra (Qt for Python, pyqtgraph; `.[dev]` includes it):

```bash
uv pip install --python .venv/bin/python -e ".[gui]"
.venv/bin/nmrawr-gui spectrum1.nv spectrum2.nv ...       # or python -m nmrawr.gui
.venv/bin/nmrawr-gui --bench spectrum1.nv ... cbcanh.nv  # time redraws on this machine
.venv/bin/nmrawr-gui work.nmrsession                     # reopen a saved session
```

The spectra given open overlaid in one Spectra window. In a Spectra window: left click
places the black crosshair, middle click (or Alt/Option + left click) the red one, and holding
the button drags it; scrolling moves the lowest contour level (away from you: up, out of the
noise), Shift + scroll pans, Ctrl + scroll zooms about the mouse, Alt (Option) + scroll steps
through 3D planes. The Settings button shows the contour settings and the view: the nucleus
and range of each axis, and for 3D data one plane or a stack of every plane in a range. Keys: `+` / `-` zoom, `f` full spectrum, `e` expand to the crosshair box,
arrows pan, Ctrl + up / down move the contour levels (Command on a Mac), up / down step
through planes in a 3D window (Shift + up / down pans there), Page Up / Page Down step planes
(Shift: 10), `m` switches between cursor and selection mode. "Set 2" in the Keys menu keeps
the arrow keys for panning. The log pane of the main window shows the redraw times. File > Save session keeps the open
windows (datasets, views, contour settings) for File > Open session; files moved since are
asked for, and one found finds the others moved with it. File > Open peak lists reads `.xpk`,
Sparky, NMR-STAR and NEF lists (3D lists whole); the Peaks tab of the settings shows them in a
window (cross or box marks, labels, which dimensions on x, y and z, the peaks in the planes
shown), and Table opens a list's peaks, sortable and filtered, with the selection shared.
Peaks are picked into the list ticked "edit" (or a new one): P picks the peak at the mouse,
Pick view and Pick box every peak above a threshold; A adds one at the black crosshair. In
selection mode (M) a click, a box or Ctrl selects peaks, Shift + drag moves them, R re-centres
them, Del deletes them; labels and comments are edited in the table; Ctrl+Z undoes. Save...
writes NEF (NMRawr's own list format, everything kept), `.xpk` or Sparky `.list` (a new file by
default), and asks first when `.xpk` or `.list` cannot keep something.

## Example

```python
import glob
from nmrawr import compare, io, peaks, plots
from nmrawr.sequence import Sequence, apply_sequence

table = io.load_peaklists(sorted(glob.glob("peaklists/*.xpk")))   # or .list, .str, .nef
# a BMRB entry as an HSQC peak table, with its sequence: io.read_bmrb(36081).table / .sequences
# optional: give the sequence (any start number, 0 and negatives allowed); it resolves
# side-chain atom names such as a bare "E" (Trp indole or Arg NE-H). Each list's numbering is
# checked first; a list that fits better at another offset is refused with that offset,
# e.g. "construct_b: 5 HN labels on Pro (...); offset -20 gives 0". Renumber it and apply again.
seq = Sequence.read("protein.fasta", start=-2)
table = peaks.renumber(table, offset=-20, peaklists=["construct_b"])
table = apply_sequence(table, seq)
csd = compare.csd_matrix(table)                 # assignment-free, every pair of lists
csp = compare.csp_matrix(table)                 # assigned, every pair of lists
plots.plot_score_matrix(csd.score, csd.missing).savefig("csd.pdf")

ref, other = csd.peaklists[:2]
per_residue = compare.assigned_csp(table, ref, [other])
nearest = compare.peak_distances(table, ref, other, pairing=csd.pairings[(ref, other)])
plots.plot_residue_bars(per_residue, nearest, other, csd.pairings[(ref, other)]).savefig("bars.pdf")

# colour a structure by the CSPs (matched by residue number; Trp indoles on NE1 as spheres)
from nmrawr import export
values = export.residue_values(per_residue, "csp", atoms=["HN", "HE1"])
scale = export.write_pymol_script(values, "csp.pml", "1x23 and chain A", title=f"{other} vs {ref}")
plots.plot_colorbar(scale, "CSP, ppm").savefig("csp_colorbar.pdf")
```

## License

GPL-3.0-or-later.
