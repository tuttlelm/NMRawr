# nmrtools

Comparison of NMR peak lists — assigned chemical shift perturbations (CSP) and assignment-free
chemical shift distances (CSD) — and, in later phases, automatic tracking of peaks through
titration and temperature series of 2D spectra, with a GUI.

Early development. Phase 0 (the analysis library ported from the CSD notebooks) is in progress;
the plan and decisions are in [docs/PLAN.md](docs/PLAN.md). The earlier scripts and notebooks
are kept unchanged in [old_scripts/](old_scripts/).

## Install (development)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
```

## Example

```python
import glob
from nmrtools import compare, io, peaks, plots
from nmrtools.sequence import Sequence, apply_sequence

table = io.load_peaklists(sorted(glob.glob("peaklists/*.xpk")))   # or .list, .str, .nef
# a BMRB entry as an HSQC peak table, with its sequence: io.read_bmrb(36081).table / .sequences
# optional: give the sequence (any start number, 0 and negatives allowed); it resolves
# side-chain atom names such as a bare "E" (Trp indole or Arg NE-H). Each list's numbering is
# checked first; a list that fits better at another offset is refused with that offset,
# e.g. "construct_b: 5 HN labels on Pro (...); offset -20 gives 0". Renumber it and apply again.
seq = Sequence.read("protein.fasta", start=-2)
table = peaks.renumber(table, offset=-20, samples=["construct_b"])
table = apply_sequence(table, seq)
csd = compare.csd_matrix(table)                 # assignment-free, every pair of samples
csp = compare.csp_matrix(table)                 # assigned, every pair of samples
plots.plot_score_matrix(csd.score, csd.missing).savefig("csd.pdf")

ref, other = csd.samples[:2]
per_residue = compare.assigned_csp(table, ref, [other])
nearest = compare.peak_distances(table, ref, other, pairing=csd.pairings[(ref, other)])
plots.plot_residue_bars(per_residue, nearest, other, csd.pairings[(ref, other)]).savefig("bars.pdf")

# colour a structure by the CSPs (matched by residue number; Trp indoles on NE1 as spheres)
from nmrtools import export
values = export.residue_values(per_residue, "csp", atoms=["HN", "HE1"])
scale = export.write_pymol_script(values, "csp.pml", "1x23 and chain A", title=f"{other} vs {ref}")
plots.plot_colorbar(scale, "CSP, ppm").savefig("csp_colorbar.pdf")
```

## License

GPL-3.0-or-later.
