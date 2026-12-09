# nmrtools plan

## Goal

A tool for NMR peak analysis built from the scripts in `old_scripts/` and the newer CSD
notebooks: comparison of peak lists (assigned CSP, assignment-free CSD), then automatic tracking
of peaks through titration and temperature series of 2D spectra (with or without assignments),
with a GUI for reviewing the tracks. Systems span all exchange regimes; titration peaks often fade
in the middle of a series and come back.

## Decisions

- The former repository contents are kept unchanged in `old_scripts/`.
- CSD uses Euclidean distances only. The squared-Euclidean cost in the repository's old
  `compare_peaks.py` was an error (it changes which peaks are paired), not an option to keep.
- Project-specific values (residue ranges, the 15N weighting, header lengths, PyMOL ranges) are
  parameters.
- The analysis library has no GUI imports, so notebooks can use it directly.
- Peak tables are pandas DataFrames (small, mixed-type, label-keyed tables; the GUI will show
  them as tables). This differs from hxex, which keeps pandas out of its core.
- Research data stays out of the repository (it is public). Regression tests read it from
  `$NMRTOOLS_TESTDATA` (default `/data/tuttle/nmrdata`) and skip when it is absent.
- GUI framework: not yet decided; leaning PySide6 with pyqtgraph for the spectrum overlay
  (matching hxex), with `.xpk` round trips so NMRViewJ stays in the workflow. An NMRFx plugin was
  set aside: NMRViewJ and NMRFx script in Jython (no numpy/scipy), so the tracker would have to be
  rewritten in Java.

## Phases

0. **Core library** (in progress): peak table, `.xpk` and Sparky input/output, CSP, CSD,
   nearest-peak distances (minCSD), temperature coefficients, PyMOL export, figures; tests
   against the notebook code.
1. **Spectra**: NMRPipe reader (nmrglue), then NMRViewJ `.nv`; noise estimate; peak picking.
2. **Tracker**: link peaks through a series all at once (not spectrum by spectrum), predicting
   positions from the motion along the series; position and intensity per point; gaps for
   peaks that fade and return; a confidence score per link; re-picking near predicted positions
   with a lower threshold; assignments carried along tracks from one assigned spectrum. First
   test: the FimH temperature series (hand-assigned at all 7 temperatures). Then the GCN4/ABD1
   titrations (intermediate exchange).
3. **GUI**: spectrum overlay with tracks, list of flagged links, fixing links by clicking,
   `.xpk` in and out.
4. **Fits**: binding curves, relaxation (T1/T2) and HDX-NMR fits, pairing for slow exchange.

## Phase 0 status

Done: `peaks` (with renumbering), `nomenclature`, `sequence`, `io` (`.xpk`, Sparky), `compare`,
`tcoeff`, `export`, `plots`, with unit tests and regression tests.

The regression tests (`tests/test_regression.py`) run the notebook functions
(`tests/reference/csd_analysis_ref.py`, a copy of
`/data/tuttle/jupyter_notebooks/compare_peaks/csd_analysis.py`, identical to the function block of
`compare_peaks.ipynb`, Apr 2026) and nmrtools on the FimH temperature lists (7) and the Ube2W
lists (5). They agree on parsed peaks and labels, CSD and CSP score matrices (with and without
penalties), peak-count differences, CSD pairings, per-label CSPs, nearest and paired distances,
and temperature-coefficient slopes. The reference itself was checked to give identical pairings
(by peak number) and scores under the notebooks' pandas 1.5.3 and under pandas 3.1.

Not yet done: BMRB input (pybmrb, an optional dependency), and porting the newer HDX-NMR,
relaxation and pybmrb notebooks (listed in "Sources").

## Deliberate differences from the notebook code

1. **Labels written with an N atom in the proton dimension are read as the amide.** Three FimH
   lists have `98.n`, `142.n` (293 K) and `135.n` (313 K) in the HN column; each peak lies on its
   residue's temperature trend, so they are typos for `.hn`. The notebooks kept them as `98.n`,
   which never matched `98.HN`, so these points were dropped from CSPs and temperature fits.
2. **Atom names follow BMRB's nomenclature table** (`src/nmrtools/data/atom_nom.tsv`, the
   `old_scripts/atom_nom.csv` file) instead of the notebooks' rules, which turned any atom
   containing E into `HE1` and any containing H into `HN`. So side-chain NH2 labels (`HD21`,
   `HE21`) no longer collide with backbone or indole labels; arginine `HE`/`NE` is the Arg NE-H,
   not the Trp indole; UCSF and PDB version 2 names are converted; and a bare `E` is resolved
   from the residue type (Trp or Arg) when a sequence or a residue name in the label gives it,
   else kept as `E` with a warning. A label with no atom is the amide (the notebooks used `unk`).
   The backbone amide stays `HN` (BMRB `H`) to match the notebooks' labels. Residue numbers may
   be 0 or negative (the notebooks' `\d+` dropped minus signs).
3. **Peaks stay in file order** (the notebooks sorted by residue with an unstable sort, so the
   order of tied rows depended on the pandas version). This only affects which of two equally
   good pairings is chosen.
4. **Each pair of samples is paired once** and the result mirrored; the optimal pairing is the
   same in both directions.
5. **The CSP penalty uses the value given**; the notebooks used 0.5 ppm whenever any penalty
   was set.
6. **Nearest and paired distances are keyed by peak number**, so they cannot be misaligned with
   the CSP table (the notebooks matched them by row position, which needed a re-sort).
7. **PyMOL values are set by residue number** in a `.pml` script and coloured with PyMOL's
   `spectrum`; the old one-value-per-CA text format is still available. The notebooks' format
   relies on the structure having exactly one CA per value, in order.
8. **Shifts are float64.** Some older copies stored them as float16; on the FimH lists that
   gave CSP errors of median 0.003 ppm and up to 0.017 ppm (proton spacing in float16 is about
   0.008 ppm near 8 to 10 ppm). Affected: `read_xpks.ipynb` and
   `FimH/forL34Kpaper/CSD/FimH_compare_peaks_CSD_analysis.ipynb`.
9. **Figures use matplotlib only** (no seaborn), return the figure and never call `show()`.
10. **Temperature coefficients are fitted per series**: `temperature_coefficients` takes the
    samples of one series. The temperature notebook's loop collects points across all reference
    series before each fit, so loading two series together (such as with and without mannose)
    would mix them into the second series' fits.

## Sequence and numbering

Sequences and renumbering are opt-in; reading lists never applies either. `apply_sequence`
looks residue types up by each list's current numbers, so a list numbered differently from the
sequence would get wrong types silently (labels such as `103.he1` carry no residue name). Before
applying, it checks each list: amide labels on a proline, indole `HE1` labels off a tryptophan
(15N spectra assumed) and residue names in labels that differ from the sequence. If another
offset gives fewer of these (among offsets that leave no more labels outside the sequence), or
every label lies outside the sequence, it raises `NumberingError` with the best offsets, unless
`force=True`. Conflicts at a numbering that fits best are reported as probable labelling errors.
When a label's residue name differs from the sequence, the label's is kept unless
`prefer_sequence=True`.

## Open questions

- **Overlapped peaks in CSD.** Residues that overlap are entered as separate peaks at one
  position (6 per FimH list, 2 in one Ube2W list). CSD counts each, so one observed peak is
  paired with two peaks in the other list. Collapse duplicates before pairing?
- **CSP penalty.** It counts the difference in the numbers of labelled peaks, not labels missing
  from one of the two lists. Keep, or penalise unmatched labels?
- **Sample `ubc-16_WT_NHSQC08112026` vs `WT-CSD-ref-08212026`** (Ube2W): the same peak count
  but a CSD of 0.25 ppm, higher than against the mutants; possibly a referencing offset.

- **Temperature-coefficient figure** colours side-chain NH (such as Trp HE1) against the
  backbone-amide H-bond threshold; show backbone only, or mark side chains?
- **PyMOL export** takes one value per residue, so for residues with a side-chain NH the caller
  chooses which atom; add an atom filter defaulting to `HN`?

## Sources

Newest versions of the analyses, outside the repository:

- CSD: `/data/tuttle/jupyter_notebooks/compare_peaks/csd_analysis.py` and `compare_peaks.ipynb`;
  later changes in `/data/tuttle/nmrdata/FimH/10-24-20_15NLDK12_TempStudy/FimH_compare_peaks_Temperature.ipynb`
  (Oct 2026).
- HDX-NMR: `/data/tuttle/nmrdata/HDX-NMR/Ube2D3/800_Mar2026/HDXNMR_Ube2D3_C85S_16mar2026.ipynb`,
  `/data/tuttle/nmrdata/HDX-NMR/hUbi/HDXNMR_hUbi_16apr2026.ipynb`.
- Relaxation: `/data/tuttle/nmrdata/FimH/Pearl_T1_T2_CPMG/FimH_T1_T2_analysis.ipynb`,
  `/data/tuttle/nmrdata/analyze_nvj_rates.ipynb` (Jul 2025).
- BMRB: `/data/tuttle/nmrdata/pybmrb/pybmrb_to_xpk.ipynb` (Aug 2026).
- Test data: FimH temperature series `.../15NK12LD/` (peak lists, `.nv` and NMRPipe spectra);
  titrations `/data/tuttle/nmrdata/titrations/GCN4_ABD1` and `/data/tuttle/nmrdata/ABD1_cAD/15Nhsqc`.
