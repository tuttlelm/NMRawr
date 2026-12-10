# SPDX-License-Identifier: GPL-3.0-or-later
"""nmrtools: NMR peak-list comparison and, in later phases, peak tracking through spectral series.

Phase 0 modules:

- `peaks`: the peak table every module shares, label parsing and renumbering.
- `nomenclature`: residue and atom names (BMRB table of naming systems).
- `sequence`: protein sequences (any starting number) and residue types.
- `io`: NMRViewJ ``.xpk`` and Sparky ``.list`` reading and writing.
- `checks`: peak-list checks (labels used by more than one peak, with probable causes).
- `compare`: assigned chemical shift perturbations (CSP) and assignment-free chemical shift
  distances (CSD, from optimal peak pairing), with the sample-by-sample score matrices.
- `tcoeff`: amide proton temperature coefficients.
- `export`: per-residue values for PyMOL.
- `plots`: matplotlib figures (each function returns a figure and never calls ``show()``).

Later phases: `spectrum` and `io` (spectra), `picking`, `folding`, `tracking` (peaks through a
series) and `transfer` (assignments carried to another spectrum).
"""

__version__ = "0.0.1.dev0"
