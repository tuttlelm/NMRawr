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

- PyMOL 3 is the target for structure output (`/usr/software/pymol/bin/pymol`). nmrtools writes
  self-contained `.pml` scripts and does not import PyMOL, so it keeps its own environment
  (PyMOL 3 bundles Python 3.10; nmrtools requires 3.11). PyMOL 3's Python already has
  `ipykernel`, so a notebook kernel with both is possible later (nmrtools would then need to
  support 3.10).

- Spectra are read with **nmrglue** (BSD; 0.12 tested with NumPy 2.4 and Python 3.11 on the
  FimH NMRPipe spectra) behind nmrtools' own reading functions. nmrglue has no NMRViewJ `.nv`
  reader, so that one is written here. The fork nmrglue-ng is not used (it installs under the
  same import name and changes processing results).
- NMR-STAR v3 files, BMRB entries and NEF files are read with **pynmrstar** (MIT, maintained
  by BMRB; NEF uses STAR syntax and NEF-Pipelines is built on it); NMR-STAR 2.1, which the
  owner's older NMRViewJ exports use, with a small parser of our own. Assigned shifts become
  peak tables (one sample per shift list), peak lists become peak tables, and the sequence comes
  with them. Writing STAR/NEF later.

- **Heteronucleus.** Every peak table records it (`nucleus_x`: 15N or 13C, from `.xpk` dimension
  names, STAR/NEF axis types; Sparky lists default to 15N). The heteronucleus weighting is a
  setting, not a constant: by default 15N divided by 5 and 13C unscaled (the owner does not
  usually scale 13C), overridable as one number or per nucleus (`scale_x={"15N": 6.5}`), since
  groups use different 15N weights, for example for disordered proteins. Lists with different
  heteronuclei are never compared. Plot axes follow the nucleus; the amide/indole numbering
  checks apply to 15N lists only; 13C values in PyMOL go on the bonded carbon.
- **13C, deferred** (with the tracker, or when a 13C project needs it): methyl naming
  (single proton `hd11`, pseudo-atoms `hd1*`/`QD1`/`MD1`, stereospecific Leu/Val methyls whose
  names swap between systems) following the owner's conventions; 13C HSQC peak tables from
  STAR shifts (one peak per methyl, CH2 pairs); 13C numbering checks (for example methyl labels
  on residues without methyls); tracking test on the cnAD/ABD1 13C titration
  (`titrations/GCN4_ABD1/chsqc`, ratios 0.28 to 11.2).

## Phases

0. **Core library** (in progress): peak table, `.xpk` and Sparky input/output, CSP, CSD,
   nearest-peak distances (minCSD), temperature coefficients, PyMOL export, figures; tests
   against the notebook code.
1. **Spectra** (in progress): NMRPipe reader (nmrglue), then NMRViewJ `.nv`; noise estimate;
   peak picking.
2. **Tracker**: link peaks through a series all at once (not spectrum by spectrum), predicting
   positions from the motion along the series; position and intensity per point; gaps for
   peaks that fade and return; a confidence score per link; re-picking near predicted positions
   with a lower threshold; assignments carried along tracks from one assigned spectrum. First
   test: the FimH temperature series (hand-assigned at all 7 temperatures). Then the GCN4/ABD1
   titrations (intermediate exchange). Overlap: peaks that overlap at the starting point form a
   cluster that carries all of its residues; a track branches off the cluster when its peak
   moves out of it (and peaks can merge into a cluster later in the series). This follows how
   the long-standing peak fitter FuDA handles overlapping resonances: overlapped peaks are
   grouped into clusters and treated together.
   Gaps (decided with the owner): where a tracked peak has no signal, the output list carries a
   placeholder peak at the predicted position, flagged as a placeholder in the peak table and,
   in `.xpk` output, with a comment saying so (other formats as their fields allow). Its
   intensity is the spectrum's value at that position (noise level), because the owner's
   intensity analyses use such values. A placeholder position may also be confirmed from other
   data (another spectrum, a 3D); the tracker keeps a position given that way. The owner's hand
   lists hold such placeholders too, sometimes with a comment, but comments in input lists are
   not trusted to be current and are not used to recognise them.
   Design and status: `docs/TRACKER.md` (first implementation in `tracking`: 96% of links agree
   with the FimH hand lists, 97% for ABD1 + cAD; the errors are at overlapped peaks).
3. **GUI**: spectrum overlay with tracks, list of flagged links, fixing links by clicking,
   `.xpk` in and out. Contour display adjustable per spectrum and for the whole overlay (the
   owner: no one setting works for all data): lowest level, level factor ("climb"), number of
   levels, positive and negative on or off, line weights and colours (series gradient or per
   spectrum). The overlay is the main view for following peaks; one-spectrum panels are a
   secondary view. `plots.plot_track_overlay` and `plots.plot_track_region` take these as
   parameters (defaults from the owner's NMRViewJ overlays: levels from 5 x noise by 1.2 up
   to each peak's top, so peaks look solid; an ordered palette whose neighbours contrast, blue
   (cold) to red (hot); whole-spectrum and zoomed views side by side).
   Layout as in the owner's NMRViewJ use: several panels at once (typically the whole spectrum
   and zoomed regions), each configurable on its own (spectra shown, appearance, levels, zoom).
   Two crosshairs, red and black, shared across panels: each reads out ppm and intensity at its
   position, together they give the difference between two points (shift, ratio), and they
   can set a zoom area (in this or another panel). Rendering must stay fast with 8+ overlaid
   spectra at 40-60 levels each (whole-spectrum matplotlib overlay of 7 spectra: about 0.8 s,
   too slow for live panning); the toolkit (likely Qt with a fast plotting library) is a
   dependency decision to discuss before phase 3.
4. **Fits**: binding curves, pH titrations (pKa), relaxation (T1/T2) and HDX-NMR fits, pairing
   for slow exchange.

   **Curvature and more than two states** (owner, Dec 2026). Use curvature, not only slopes,
   in temperature and binding series alike:

   - **Per-residue models with selection.** Fit straight line, curve and two-state sigmoid on
     linear baselines (midpoint Tm or K, dH, d-delta) to each residue, and choose between
     them with an information criterion.
   - **Shared midpoints.** Fit groups of residues with one midpoint and compare with separate
     fits. Residues sharing a midpoint report one cooperative process; separate groups point
     to more than two states. Shared fits can place a midpoint just outside the measured
     range, which single residues cannot.
   - **Path curvature in the 1H-15N plane.** A track that changes direction partway shows two
     processes with different shift directions. The tracker already reports curvature and
     departure from the shared progress.
   - **Binding.** The same shows as titration curves unlike single-site binding, residue groups
     with different midpoints, and bent paths.
   - **Slow exchange.** Populations come from minor-peak heights (as for apo FimH L34K, where
     K = 1 would fall near 250K).
   - **Temperature scale first.** Every Oct 2026 FimH series shares a bend of about
     -0.025 ppb/K^2 (about 8 ppb at mid-range over 278-313K), most likely from the temperature
     scale or the linear water-reference formula. Remove it, or better, calibrate the sample
     temperature (methanol or ethylene glycol) at the set points, before interpreting
     curvature or midpoints. After subtracting it, 20-32% of residues still curve by more than
     5 ppb, well above the 0.3-0.4 ppb repeat precision.
   - **r2 is not a curvature measure.** It mostly reflects slope size (FimH L34K + Man: r2 <
     0.98 for 87% of residues with abs(Tcoeff) < 2 ppb/K, none above 4).
   - **Leads from cubic fits (8 points, so leads only).** Residue 31 inflects at 306-310K in WT,
     WT + Man and L34K; pocket-loop residues 130-136 inflect near 296-299K in WT and WT + Man.

Later, not scheduled (owner, Dec 2026): analyses of 3D triple-resonance data (HNCACB/CBCANH,
CBCACONH, HNCO, TOCSY/NOESY-HSQC). Current automatic assignment methods are not good enough
for the owner's proteins (disordered, crowded): ARTINA, considered the best, did well on the
easy parts and not on the hard ones (`nmrdata/ARTINA`), so it added little to manual
assignment. The value is in the hard parts, so the aim is assisted checking and assignment
there rather than a black box: strips at HSQC peak positions, picking per strip, sequential links
(i / i-1 CA, CB, C) scored with residue-type likelihoods, a check of existing assignments
(does each residue's i-1 match its neighbour's i, as for nAD 89-92 in `docs/TRACKER.md`), and
candidate assignments with probabilities for the owner to confirm. 3D-confirmed positions at a
titration's end point can then anchor the tracker. The 3D reader already reads `.nv` 3Ds
(nAD + ABD1 CBCANH/CBCACONH: 48 x 128 x 816).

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

Also done: NMR-STAR files of both versions, BMRB entries by ID and NEF files (`io.star`):
assigned shifts become HSQC-type peak tables with sequences, and 2D peak lists are read too
(NMR-STAR spectral peak lists, NMRViewJ project saves in either version, NEF peak lists).
Version 3 and NEF use pynmrstar; NMRViewJ v3 saves lack the `data_` line STAR requires and get
one. Version 2.1 and bare STAR loops use a small parser (`io.star21`), since pynmrstar refuses
them. All 11 STAR files found under `/data/tuttle/nmrdata` read, and every list fits its own
sequence (no conflicts in `check_numbering`). Writing STAR/NEF is left for later.

Not yet done: porting the newer HDX-NMR and relaxation notebooks (listed in "Sources"), which
belong to phase 4.

## Phase 1 status

Done: `spectrum` (`Spectrum`, `Axis`), `io.nmrview` (`.nv` and `.par`), `io.spectra`
(`read_spectrum`; NMRPipe and Sparky `.ucsf` through nmrglue), `picking` (`estimate_noise`,
`pick_peaks` for 2D 1H-X spectra), `folding`, with tests (`tests/test_spectra.py`,
`tests/test_folding.py`).

- **Array order** follows NMRPipe and nmrglue: the direct dimension is the last array axis, and
  `axes[i]` describes array axis `i`. Shift of point `i` (0-based):
  `ref_ppm + (ref_point - i) * sw / (sf * size)`, which is both NMRPipe's and NMRViewJ's scale.
- **`.nv` layout**, worked out from the files and checked point for point against NMRPipe
  copies (FimH 298K `test2.ft`, Mikaela 1204 and 133, and the 3D GCN4 HNCA planes): 2048-byte
  header with the magic number `0x3418ABCD` (which gives the byte order), 128 bytes per
  dimension from byte 1024, then float32 tiles, `ceil(size / block size)` per dimension. The
  header's own block counts and strides are wrong in 2775 of the 8509 `.nv` files under
  `/data/tuttle/nmrdata` (larger than the data), so they are not used; the ceil rule fits the
  size of every one of them. All are little-endian; big-endian files (only in old data outside
  `nmrdata`) are read too, since the magic number gives the byte order.
- **`.par` files** (NMRViewJ's saved parameters) are applied by default, as NMRViewJ does: in
  572 of the 1734 dimensions with one (`nmrdata`), the reference differs from the `.nv` header (the
  spectrum was re-referenced in NMRViewJ), and peak lists picked there use the `.par` value.
  Its reference point is 1-based. Its `property` lines (titration concentrations such as
  `protcon`, `ligcon`) are kept in `Spectrum.properties` for the tracker and the fits.
- **Noise**: lower quartile of tile-wise MAD noise. Within 2% of the standard deviation of an
  empty strip on the FimH spectra; the MAD of the whole spectrum is 25-35% too high (peaks, t1
  noise). Clipping with grown peak masks also works but needs a mask size per spectrum.
- **Picking**: local maxima above `threshold` x noise (default 10), refined by a Gaussian through
  three points per axis (a parabola through the logarithms), widths at half height in ppm.
  Lines made as `ft2.com` makes them (sine-bell squared, zero-filled to twice the points) have
  2.5 points per half-height width in 15N: the Gaussian gives the height within 0.5%, a parabola
  up to 4% low, the grid value up to 11% low. NMRViewJ reports the grid value and positions from
  a parabola, so our heights are 3-5% above its `int` and our 15N positions differ from its
  by a median 0.006 ppm (1H positions agree to 0.0001 ppm). At 10 x noise the picker finds every
  hand-picked FimH peak (152-154 per temperature, 200-220 picked) except five that were placed by
  hand on the shoulders of overlapped peaks; separating those needs fitting (phase 2 clusters).

- **Folding** (`folding`). Narrow 13C windows are deliberate (methyl spectra), so folded peaks are
  common: in the cnAD/ABD1 ratio 0.28 CHSQC (35 ppm window) 94 of the 212 peaks matched to the
  full-width spectrum are folded (92 once, 2 twice), e.g. Lys CE at 42 ppm seen at 7 ppm and Thr
  CB at 74 ppm seen at 4 ppm. Decisions (with the owner):
  - Whether a peak is folded cannot be told from one spectrum, and is never guessed. The sign of
    folded peaks depends on the experiment (constant-time CHSQCs give signs by the number of
    attached carbons; that experiment is not the usual one) and is not used.
  - Lists that carry assignments give true shifts; lists of bare positions (picked, or `.xpk`
    without labels) give positions as seen, which may be folded.
  - Peak tables record the window (`sw_x`, `top_x`; `.xpk` headers give `sw_x`, but they
    describe the dataset they name, which may not be the list's spectrum) and the folds
    (`fold_x`, NA when unknown). `ppm_x` is the true shift when the fold is set or the peak is
    assigned. Folds are set by hand (`set_folds`, also one value for a whole list), from a
    full-width list of the same sample when one exists (`folds_from_reference`; not routine),
    or for assigned peaks from the window (`fill_folds`). The tracker sets them on the peaks
    of tracks whose fold is known (assigned seeds, or folds inferred where the series mixes
    spectral widths; `docs/TRACKER.md`, "Folding and spectral widths").
  - CSD and nearest-distance comparisons warn (`check_windows`) when the lists have different
    windows and peaks of unknown fold, or when true shifts of one list lie outside the window of
    a list with unknown folds.
- **Water**: in that CHSQC 247 of 478 picks lie on the water line (1H 4.65-4.85 ppm, t1 noise).
  `pick_peaks(exclude=...)` leaves such bands out; nothing is excluded by default, since the
  water shift moves with temperature.
- **t1 ridges** (Dec 2026; owner: flag, at least, rather than reject): each picked peak gets
  `snr_column` (height over the robust noise of its own 1H column) and `ridge` (below 5 there,
  under a peak at least 8 times stronger on the same 1H line), with the comment "possible t1
  ridge"; `reject_ridges=True` drops them. Hand-listed peaks stand 8-80 times above their
  column noise; the rule flags 0-51 peaks per spectrum (most on FimH 283K, 405 picks), of which
  1 assigned peak in each of two cnAD spectra and none elsewhere. On nAD + ABD1 (a disordered
  protein: intense, sharp peaks) about half the peaks left over by the tracker lie on such
  ridges.

- **Titration check** (ABD1 + cAD, `ABD1_cAD/15Nhsqc`, 8 spectra with hand-placed lists of 75
  peaks at every point). The `.xpk` dataset field is not a guide to the spectrum: all 8 lists
  name a 2008 spectrum (`112508_Gal11_alone.nv`), since the list was copied and its peaks moved
  by hand, and the owner rarely updates it when following peaks. nmrtools never uses it to pair
  a list with a spectrum; the lists were matched here by the picked maxima they sit on (each
  list fits one spectrum, 80-88% of its peaks within 0.01 ppm, the next spectrum at most 75%).
  Spectrum ratios are ABD1:cAD (`ratio9p575` is the `10to1` list).
  - Picking at 10 x noise finds 62-66 of the 75 hand peaks, at 5 x 65-69 (109-122 picks against
    96-106), at 3 x 66-71 but with 490-580 picks (noise). 5 x noise is a usable lower threshold
    for series; 3 x is not, without a guide to where peaks should be.
  - The misses are of two kinds, both for the tracker: overlap clusters (226, 227 and 236 on one
    maximum at 8.25/120.7 ppm from 1:2 on; 182 with 189, 173 with 217) and peaks without signal
    that the hand lists carry along (234 falls from SNR 38 to 4 at 1:1 and stays; 175 and 196
    have none at any point). 175 is also entered at its true shift (103.3 ppm), outside the
    105.1-129.1 ppm window, as assigned lists are.

Next: possibly recognising t1-noise ridges instead of excluding bands by hand; then the tracker.

## Deliberate differences from the notebook code

The notebooks are the reference the regression tests check against, not ground truth. Where
they are wrong or fragile, nmrtools does better; each difference is listed here and tested.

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
5. **The CSP penalty counts labels found in only one of the two lists**:
   `(sum of CSPs over shared labels + penalty * unshared) / (shared + unshared)`. The notebooks
   used the difference in label counts, `(sum + penalty * |n_ref - n_sample|) / max(n)`, which
   misses labels lost from one list and gained in the other (FimH GtoP `L34K_Mannose` vs `R60P`:
   count difference 1, 9 unshared labels), and used 0.5 ppm whatever penalty was given. A penalty
   below the mean CSP lowers the score. Labels missing by design (a residue mutated to proline)
   are still penalised; excluding them needs a sequence per sample (later).
6. **Nearest and paired distances are keyed by peak number**, so they cannot be misaligned with
   the CSP table (the notebooks matched them by row position, which needed a re-sort).
7. **PyMOL scripts match values by residue number and atom, not by order.** The notebooks wrote
   one value per line and a `.pml` assigned them in turn to the CAs of the object (coloured with
   `color_b.py`), so any gap or numbering offset shifted every later value. `write_pymol_script`
   writes one self-contained script: values in the b-factors of CA (backbone) or the side-chain
   nitrogen (NE1, ND2, ...), explicit colours from the same `ColorScale` as
   `plots.plot_colorbar`, side-chain nitrogens as spheres, grey for residues without a value, a
   numbering offset or mapping to the structure, and a check that prints values that found no
   atom. `residue_values` picks one value per residue and atom (backbone `HN` and the major
   state by default) and refuses ambiguous input. The one-value-per-line format is dropped.
8. **Shifts are float64.** Some older copies stored them as float16; on the FimH lists that
   gave CSP errors of median 0.003 ppm and up to 0.017 ppm (proton spacing in float16 is about
   0.008 ppm near 8 to 10 ppm). Affected: `read_xpks.ipynb` and
   `FimH/forL34Kpaper/CSD/FimH_compare_peaks_CSD_analysis.ipynb`.
9. **Labels on more than one peak in a list are left out of CSPs and fits, with a warning.**
   The notebooks silently used the last peak, which in FimH `V27CL34C_Mannose` was the
   tryptophan indole for W103 and W146 (see "Overlapped peaks and duplicated labels").
10. **Minor-state letters are kept** (`280b.hn` is state `b` of residue 280). The notebooks
    kept only the digits, so a minor state collided with the major peak of the same residue.
11. **Figures use matplotlib only** (no seaborn), return the figure and never call `show()`.
12. **The temperature-coefficient figure shows backbone amides by default**, coloured by the
    -4.5 ppb/K threshold, which was established for backbone amides; side chains and minor
    states are optional and hatched, not coloured by the threshold.
13. **Temperature coefficients are fitted per series**: `temperature_coefficients` takes the
    samples of one series. The temperature notebook's loop collects points across all reference
    series before each fit, so loading two series together (such as with and without mannose)
    would mix them into the second series' fits.

## Overlapped peaks and duplicated labels

Overlapped residues are separate peaks, whether entered as copies at one position (one way of
assigning a highly overlapped peak) or at nearly the same position. They count separately in
CSD, peak counts and CSPs.

A label used by more than one peak in one list is a different matter and is checked
(`nmrtools.checks.check_duplicate_labels`, logged by `load_peaklists`). Causes: a tryptophan
indole labelled like the backbone amide (recognised from the residue's `HE1` and `HN` positions
in the other lists, since indole shifts vary too much for a fixed region: FimH W146 HE1 is near
7.1 ppm), peak doubling (two conformations; peaks close together), a label entered twice, or an
assignment error. Duplicates are warned about, never resolved silently: CSPs and temperature
fits leave such a label out of that list and log a warning (`duplicates="skip"`), or stop
(`"error"`). The notebooks' behaviour (silently using the last peak) is not offered. Peak
numbers do not link peaks across lists (they match only when
later lists were made by shifting the peaks of an earlier one; in the FimH temperature series 3
of 152 labels keep one number), so they cannot say which duplicate is meant. Found so far in
FimH `GtoP_analysis`: `V27CL34C_Mannose` W103 and W146
(indole as backbone), `L34K` 17 and `V27CL34C` 118 (unexplained).

## Minor states

A letter right after the residue number marks a minor state (`280b.hn`, `280b.n`; `c` for a
third), the convention already used in the ABD2 titration lists. It is kept in the label
(`280b.HN`) and the `state` column, matches only the same state in other lists, and shares the
residue number and type of the major state. `a` is the major state (the same as no letter), so a
list with both `280` and `280a` has a duplicated label. Letters are lower-cased. Comparing a
minor state with the major one (bound against free in slow exchange) belongs to the slow-exchange
step (phase 4).

PDB insertion codes (`52A` in antibody numbering) use the same notation but name a different
residue. They are not supported, as no current project uses them; supporting them would be an
explicit option, with numbering from the structure.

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

- None at present.

## Notes

- **Assignment transfer between homologs.** `Nicole/peaklists_Ube2W` holds `ubc-16_WT_NHSQC08112026`
  (UBC-16, a homolog from another species, 800 MHz, 114 of 150 peaks assigned, better spectra
  in general) with human Ube2W lists (`WT-CSD-ref-08212026` and mutants, unassigned). Their CSD
  of about 0.25 ppm reflects the different proteins; the Ube2W mutants sit close to
  `WT-CSD-ref` (0.05 to 0.12). The reason to compare them is to transfer assignments from
  UBC-16 to Ube2W where the structure is conserved. That uses the tracker's machinery: a
  sequence alignment to map residue numbers (`renumber(mapping=...)`), peak pairing, and a
  confidence per proposed transfer, since only conserved regions will carry over. A good test
  case once the tracker exists.
  Two features, in this order (owner, Dec 2026):
  1. *Assignment transfer* (wanted first): expected positions for the target's residues from
     the aligned residues of the assigned homolog (identical residues tight; substitutions
     looser, perhaps corrected by residue-type random-coil differences; nothing across
     alignment gaps), then one assignment of the target's peaks to residues with the tracker's
     cost (heavy tail, "unassigned" allowed, shared peaks) and a confidence per transfer.
  2. *Titration helper*: anchors from a related series (built, optional mode,
     `docs/TRACKER.md`); for homologs it would need the same residue map and per-residue
     spreads.
  Most Ube2W and UBC-16 datasets are not available yet (the `.nv` files the Ube2W lists name
  are not in nmrdata), so neither can be tested on them. The machinery can be tested now on
  constructs of one protein: nAD (1-100) and cAD (101-134) assignments transferred to cnAD
  (free shifts agree to 0.011 ppm), and nAD to mini-nAD, all with hand lists to score against.
  The mini-nAD lists are numbered on the mini construct's own sequence (shifts match nAD with
  the map nAD 1-20 as is, 41-51 -> 21-31, 61-100 -> 32-71; deletions 21-40 and 52-60).

  Status (Dec 2026): `nmrtools.transfer.transfer_assignments` (feature 1). Expected positions
  from the source (renumbered by an optional map; residues it leaves out are not transferred),
  one optimal assignment of the target's peaks with the tracker's cost, a confidence per
  transfer from how much worse the best assignment gets without it, and a referencing offset
  and spread estimated from the confident transfers (`spread="auto"`); `spread_scale` loosens
  residues known to differ otherwise. `TransferResult.peak_table` labels the target's peaks (a shared
  peak is listed once per residue). Results against the target hand lists (peaks picked at 5 x
  noise; scorable = hand peak on a picked peak):

  Sites (`nmrtools.sites`): where the target's sequence differs from the source's (deletion
  junctions, found from the map; construct ends the target continues past and mutations, given
  as `sites`, e.g. 100.5 for nAD's end inside cnAD), residues within `site_width` (4) get
  `site_factor` (4) times the spread and at most `site_confidence` (0.5): their transfers are
  proposals to check, because where surroundings change a peak near the old position may be
  another's. Anchors (`anchors_from_template`) take the same `mapping` and `sites` (looser
  spread only). Results against the target hand lists (peaks picked at 5 x noise; scorable =
  hand peak on a picked peak):

  | source -> target | transferred right | confidence > 0.9 (wrong) |
  |---|---|---|
  | nAD free -> cnAD free (2014, same conditions), site 100.5 | 51 of 53 (57 scorable) | 51 (0); 52 (1) without the site |
  | cAD free (2009) -> cnAD free (2014), site 100.5 | 18 of 18 | 18 (0) |
  | nAD 0.57 -> cnAD 0.28 (bound), site 100.5 | 41 of 44 | 38 (0); 39 (1) without |
  | nAD free -> mini-nAD free (2012), map (junctions 20.5, 31.5) | 36 of 59 | 31 (1); 40 (10) without sites |

  Next to a difference the source's shifts may not hold at all: mini-nAD residues within a few
  of a deletion sit 0.05-0.4 ppm from their nAD shifts (median elsewhere 0.019), cnAD 99 sits
  0.07 ppm from nAD 99 with an unassigned peak 0.007 ppm from the expected position, and the
  terminal 100 moves 1.2 ppm. A looser spread alone did not stop 99 going to that peak with
  confidence 1; the cap does. The confidence says a transfer is unambiguous given the spreads,
  not that the residue's surroundings are unchanged.

  Not yet: building the residue map from a sequence alignment (homologs: spreads by sequence
  identity); effects through space (folded proteins; owner: possible for any of these sites,
  less likely in an IDP), planned as a helper that reads residue neighbours within a distance
  of a site from a PDB file (coordinate lines parsed directly, no new dependency) and gives
  them a factor through `spread_scale`; transfer into a crowded target where several residues
  are missing (the "no peak" choice costs as much as a peak at 15 spreads).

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
