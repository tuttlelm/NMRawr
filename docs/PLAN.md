# NMRawr plan

## Goal

A tool for NMR peak analysis built from the scripts in `old_scripts/` and the newer CSD
notebooks: comparison of peak lists (assigned CSP, assignment-free CSD), then automatic tracking
of peaks through titration and temperature series of 2D spectra (with or without assignments),
with a GUI for reviewing the tracks. Systems span all exchange regimes; titration peaks often fade
in the middle of a series and come back.

## Decisions

- **Name: NMRawr** (owner, 16 Dec 2026; package `nmrawr`, formerly `nmrtools`). "NMR Tools"
  is a company's name and `nmrtools` is taken on PyPI. Every stored form of the name changed
  with it (session format, NEF tag prefix, settings, the `NMRAWR_*` test variables); files
  written under the old name are converted rather than read under both names, as there are no
  other users yet.
- The former repository contents are kept unchanged in `old_scripts/`.
- CSD uses Euclidean distances only. The squared-Euclidean cost in the repository's old
  `compare_peaks.py` was an error (it changes which peaks are paired), not an option to keep.
- Project-specific values (residue ranges, the 15N weighting, header lengths, PyMOL ranges) are
  parameters.
- The analysis library has no GUI imports, so notebooks can use it directly.
- Peak tables are pandas DataFrames (small, mixed-type, label-keyed tables; the GUI will show
  them as tables). This differs from hxex, which keeps pandas out of its core.
- Research data stays out of the repository (it is public). Regression tests read it from
  `$NMRAWR_TESTDATA` (default `/data/tuttle/nmrdata`) and skip when it is absent.
- GUI framework (owner, 14 Dec 2026): PySide6 (as hxex) with pyqtgraph for the spectrum
  windows, as the optional `gui` extra (`PySide6-Essentials>=6.8,!=6.12.0` as in hxex,
  `pyqtgraph>=0.13.7`, `contourpy>=1.2`; `dev` adds pytest-qt and the extra). `.xpk` round
  trips keep NMRViewJ in the workflow. Design: `docs/GUI.md`. An NMRFx plugin was
  set aside: NMRViewJ and NMRFx script in Jython (no numpy/scipy), so the tracker would have to be
  rewritten in Java.

- **Peak table column `peaklist`** (Dec 2026; `docs/GUI.md`, "Names"): the name of the list a
  peak comes from. It was called `sample` (as in the notebooks), which is kept for the sample
  itself (GUI.md, "Samples and conditions"). The functions, arguments and attributes named after
  it were renamed with it (`peaks.peaklists`, `peaklist_rows`, `peaklist_nucleus`;
  `peaklist=`, `peaklists=`; `TrackResult.peaklists`, `CsdResult.peaklists`, `Pairing.peaklist`
  and `n_peaklist`, `NumberingCheck.peaklist`, `TransferResult.target_peaklist`; output columns
  of the CSP, duplicate-label and tracker tables). The old names still work with an
  `NmrawrDeprecationWarning` (a FutureWarning, shown by default): tables with a `sample`
  column and no `peaklist` are renamed where NMRawr receives them (peak, fixed-link, anchor,
  CSP and link tables). Not covered: scripts reading `["sample"]` from tables NMRawr returns
  (KeyError). A table with both columns warns on every use, since such a table most likely
  comes from a script that sets `sample` to name the list; when sample labels become a column
  (GUI.md, "Order of work", step 3), that warning goes. The tests turn these warnings into
  errors, so NMRawr and its tests use only the new names.

- PyMOL 3 is the target for structure output (`/usr/software/pymol/bin/pymol`). NMRawr writes
  self-contained `.pml` scripts and does not import PyMOL, so it keeps its own environment
  (PyMOL 3 bundles Python 3.10; NMRawr requires 3.11). PyMOL 3's Python already has
  `ipykernel`, so a notebook kernel with both is possible later (NMRawr would then need to
  support 3.10).

- Spectra are read with **nmrglue** (BSD; 0.12 tested with NumPy 2.4 and Python 3.11 on the
  FimH NMRPipe spectra) behind NMRawr's own reading functions. nmrglue has no NMRViewJ `.nv`
  reader, so that one is written here. The fork nmrglue-ng is not used (it installs under the
  same import name and changes processing results).
- NMR-STAR v3 files, BMRB entries and NEF files are read with **pynmrstar** (MIT, maintained
  by BMRB; NEF uses STAR syntax and NEF-Pipelines is built on it); NMR-STAR 2.1, which the
  owner's older NMRViewJ exports use, with a small parser of our own. Assigned shifts become
  peak tables (one peak list per shift list), peak lists become peak tables, and the sequence comes
  with them. Writing STAR later.
- **NEF is NMRawr's own peak-list format** (owner, 16 Dec 2026): standard NEF tags plus
  `nmrawr_`-prefixed ones for what NMRawr adds (labels as written, comments, fixed peaks,
  the dataset, later the tracker's fields). `.xpk` stays a compatible exchange format without
  those. Design: GUI.md, "Peak lists", "Writing".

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
   too slow for live panning); toolkit: PySide6 + pyqtgraph (owner, Dec 2026).
   Design, decisions and open questions: `docs/GUI.md` (separate Spectra windows, 3D planes,
   projections and strips, peak lists and tables, a peak inspector, sessions, and samples with
   their conditions and shift lists, towards an NMR-STAR writer for BMRB deposition).
   Status (Dec 2026): the prototype is in `nmrawr.gui` (`nmrawr-gui`; GUI.md, "Order of
   work", step 1). On this workstation the 7-spectrum FimH overlay pans at about 20 ms per
   redraw offscreen, which is live. Measurements on macOS, Windows and a remote desktop are
   still to come.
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
`compare_peaks.ipynb`, Apr 2026) and NMRawr on the FimH temperature lists (7) and the Ube2W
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
belong to phase 4 (HDX-NMR: design and status in "HDX-NMR (phase 4)").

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
  by hand, and the owner rarely updates it when following peaks. NMRawr never uses it to pair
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

## HDX-NMR (phase 4)

Design agreed with the owner (Dec 2026) on the first use case, the FimH Oct 2026 data
(`/data/tuttle/nmrdata/FimH/HDX_NMR/Oct2026_600MHz`). The analysis follows the generalised
Linderstrom-Lang (GLL) model for exchange in H2O/D2O mixtures (Amide Hydrogen-Deuterium
Exchange in Isotopically Mixed Water, ACS Phys. Chem. Au, doi 10.1021/acsphyschemau.5c00127). In
that model one experiment in a mixture gives both protection factors and fractionation factors.
Data, sample conditions and results of that analysis are in its own notes,
`Oct2026_600MHz/claude_analysis/README.md`; this section keeps what bears on nmrawr.

**Processing lessons** (to carry into processing advice or checks):
- **Phase on the D2O series, not the H2O reference.** Measured per peak on the sum of the
  first 10 D2O spectra; the old phases were off by 4-23 deg (at 15 deg heights are 3.4 % low
  and a quarter of the dispersive signal leaks onto neighbours), and references can phase
  6-9 deg differently from their series.
- **No 15N baseline correction (`POLY -auto`) for intensity series.** It left dips of up to
  1.8 x noise beside strong peaks and coupled residues, because the correction in a column
  depended on other peaks decaying at their own rates. A 1H `POLY` is harmless.
- **No 15N linear prediction for intensity series.** It changes I/I_ref by -1 to -4 % (most for
  weak peaks), with 5-7 % scatter.

**Times.** Each spectrum's time is the midpoint of its acquisition, from the audit trail
(`started at` and the end of `zg`), relative to t0. The notebooks read acqus line 7, written
when the acquisition ends: rates are unchanged, but the amplitude at t = 0 is overestimated by
e^(k dt) (1.45 x at 0.15 /min), and it enters phi.
- An expno with an empty audit trail gets its acqus `DATE` (start of the recorded scans) plus
  the series' median start-to-midpoint time, and is flagged.
- Without a recorded mixing time, t0 can be set as a lead before expno 2's zg start
  (`t0_lead`).
- Audit trails can say "acquisition aborted" at the end of a full-length run; check the data
  before dropping such an expno.

**Intensities.**
- **Positions:** the list moved by its median offset and re-centred on the H2O reference, then
  on the sum of the first D2O spectra after applying that series' own offset from the
  reference (D2O spectra sat +0.009 to +0.019 ppm 1H from it). Without the offset, peaks whose
  maximum fell on the search window's edge kept the reference position and were measured on
  their flank, at a third of their height.
- **Labels:** unlabelled list peaks and duplicated labels are left out with a warning (the
  "Overlapped peaks and duplicated labels" policy); they can still enter the deconvolution as
  unassigned components.
- **Heights:** at the re-centred positions, with noise per spectrum (`picking.estimate_noise`),
  not the notebooks' 2 x mean of negative intensities.
- **Position drift:** checked by default. Spectra are summed in chunks of 25 expnos and the
  strong isolated peaks re-centred; the median shift against the early sum is the series'
  shared drift. When it passes 0.1 linewidth in either dimension, positions follow it
  (interpolated per expno, rounded so that deconvolution plans can be reused). One shared
  shift, not per peak: re-centring each peak in each spectrum follows the noise once the peak
  has decayed and pushes late heights up. In the FimH data only one of eight series needed it;
  a referencing drift of 0.15 width had made slow residues look like slow decays.
- **Internal standards:** strong, unoverlapped residues that do not exchange over the series
  (last 10 / first 10 > 0.9). They set the scale of late blocks after sample swaps (2-5 %) and
  the early-D2O / H2O-reference ratio used to judge flat traces.
- **Solvent:** D2O lowers intensities relative to H2O by residue (0.70-0.84 on average, IQR
  about 0.87-1.05 around that); the reference scale and the standards absorb the average only.
- **Overlap:** hand-made overlap lists and a distance cut each miss real overlaps (on FimH,
  14 of 25 and 12 of 28 pairs in common). The measure is crosstalk, the neighbours'
  contribution at a peak's position relative to its own amplitude, through the series and over
  every picked peak, not only listed ones. It is asymmetric: a weak peak beside a strong one is
  affected, not the other way round.
- **Deconvolution** (first version, `claude_analysis/deconv.py`, to move into the library):
  - Lineshapes per dimension from the acquisition (points, spectral width), the processing
    window and a decay exp(-r2 t - (g t)^2) fitted to the median profile of isolated peaks,
    per series from the sum of its first 10 spectra. The 1H lines are partly Gaussian; an
    exponential alone gives too heavy tails. Shape rms 0.014-0.022 of the height (1H),
    0.007-0.011 (15N).
  - Amplitudes of every listed peak and every component within 2 widths, at fixed positions,
    plus a constant, by linear least squares on the points within 0.6 width of the components.
    Unassigned peaks are picked in the reference and the early sum; near a listed peak not
    re-centred, a picked peak must be more than 1 width away (it may be the listed peak,
    displaced).
  - Peaks closer than 0.1 width are one component (their amplitude is the sum); otherwise two
    list peaks at one position make the system singular and chain neighbours into one group.
  - Unresolvable: amplitudes anticorrelated below -0.8, a non-finite correlation, or closer
    than 0.1 width; their summed amplitude is fitted and flagged.
  - Errors scaled by the measured scatter of the standards (2.5-2.9 x, as expected from
    zero-filling: 2 x in 1H, 4 x in 15N).
  - Validated: amplitude = height for isolated peaks (0.98); residuals at noise (1.09 x); a
    real peak copied 0.35-1 width from another changes the other's amplitude by -0.02 to
    +0.01 of its own; synthetic pairs recovered down to 0.35 width. Heights and deconvolution
    agree where both give a rate (median log10 ratio 0.005-0.008); several height "rates" were
    a neighbour's tail.
  - Not yet: positions per spectrum or from the tracker for peaks absent from the early sum;
    per-peak 1H widths.

**Models.** Each residue is fitted to I(t) = a exp(-k t) + c, weighted by the per-spectrum
noise, and compared with a constant (F-test, as in the notebooks). Intrinsic rates come from
`nmrawr.kint`: k_int,mix = kforw + kback and K_back = kback / kforw.
- **100 % D2O:** c is fixed from x (about 0.8 % for an unprotected amide at x 0.99), and
  P = k_int / k_obs (Linderstrom-Lang).
- **Mixtures:** c is free.
  - phi = (a / c) (1 - x) / x;
  - delta = K_back (a / c) - 1 = K_back phi x / (1 - x) - 1 (the paper's delta = K_back phi - 1
    holds at x = 0.5 only);
  - P from k_obs = (k_int,mix / P) (1 - K_back / (1 + K_back) * delta / (1 + delta));
  - P' = P (1 + delta) and ddG_op = RT ln(1 + delta).
- **Which residues give what:** a rate is resolved when k t_first <= 3 and k t_last >= 0.1 (as
  in hxex's `fit_decay`). phi also needs the plateau reached (k t_last of about 3 or more).
- **Classes the first analysis showed are needed:**
  - *Flat traces have no rate.* A constant fits equally well with k -> 0 and k -> infinity, so
    a trace without a significant decay (p >= 0.001) is classed by its level against the H2O
    reference, scaled by the standards: near 1 slow; near 0 in D2O, or near the plateau in a
    mixture, fast. Its k is not reported.
  - *Unresolved fast phase.* A fitted i0 outside 0.75-1.33 of the reference-scaled full
    intensity means a phase before the first spectrum: the rate is the slow phase's, and i0
    and h give no phi.
  - *Non-negative amplitude* (i0 >= 0), so a rising trace is not fitted as a decay.
  - *Negative level:* a fitted constant below -3 standard errors is "unclear (negative
    level)", not fast: the amplitude went to a neighbour or the position is wrong.
- **Checks:** lnP from a mixture (GLL) against 100 % D2O (LL), with the paper's mean absolute
  and mean signed relative deviations. A median offset can come from the mixture's pL
  assumption (0.1 in pL moves lnP by 0.23) or from a real solvent effect.

**Sample temperature.** In the FimH comparison, runs of the same proteins on one spectrometer,
years apart at the same set temperature, were about 4 K apart; that alone changes k_int about
2x. Peak positions can
show it: per-residue position differences between runs (median removed) regressed on the
residues' temperature coefficients give the temperature difference, independent of
referencing. A library helper for this ("apparent temperature from peak positions", given
temperature coefficients from a temperature series) is a candidate; the scripts are in
`claude_analysis/checks/` (`pos_ph.py`, `t600_800.py`; `temperature_survey/tscale.py` for
placing a spectrum on a series' scale, `ubc6.py` and `ube2w.py` for the assignment-free use).
Absolute lnP needs calibrated temperatures. What the checks showed a helper needs:
- **Confident links only.** Coefficients from a tracked series must leave out placeholders
  and doubted links. One residue fitted through them (+19 ppb/K, where the other series give
  -4.4) pulled an estimate from 5.3 K to 0.9 K.
- **Robust regression with a leverage check,** for the same reason: a single extreme
  coefficient dominates a least-squares slope.
- **Pairs over placement.** Regressing two spectra's position differences on the slopes was
  more precise (repeats within about 0.2 K) than placing each spectrum on the series' scale
  separately (about +-1 K).
- **Assignment-free mode:** a coarse grid for the global offset, then mutual nearest
  neighbours, matched step by step along the reference series (5 K steps). Without the steps,
  the global 1H shift against the lock (about +7 ppb/K) defeated the matching at the ends of
  the series.
- **Controls** from the reference series itself (spectra 5 and 10 K apart gave 4.9-5.1 and
  10.1-10.3 K, r 0.98-0.99), to show the method resolves temperature on that protein.
- **Stated limits.** A pattern that correlates weakly with the slopes (r about 0.4, where a
  real step gives about 0.9) is a sample change, not a temperature. The coefficients carry the
  reference spectrometer's temperature steps: two uncalibrated spectrometers' scales differed
  by about 10 % over 35 K.

**Status (Dec 2026):**
- `nmrawr.kint` is ported from `hxex.kint`.
- `nmrawr.hdx` gives the times (Bruker), the decay fits and the LL/GLL protection and
  fractionation.
- The FimH analysis (Oct 2026 and the 2023-24 runs) is in `Oct2026_600MHz/claude_analysis`
  (`analyse_hdx.py`, `deconv.py`, `plot_hdx.py`, `compare_2023.py`; notes in its `README.md`).
  Output names carry the ligand (`WT_Man`, `L34K_Man`), so they are not mistaken for apo
  samples (owner, Dec 2026).

Next: positions from the tracker for peaks absent from the early sum, then intensity extraction
(re-centring, drift check, deconvolution, crosstalk) and the fits and classes in the library,
with tests.

## Deliberate differences from the notebook code

The notebooks are the reference the regression tests check against, not ground truth. Where
they are wrong or fragile, NMRawr does better; each difference is listed here and tested.

1. **Labels written with an N atom in the proton dimension are read as the amide.** Three FimH
   lists have `98.n`, `142.n` (293 K) and `135.n` (313 K) in the HN column; each peak lies on its
   residue's temperature trend, so they are typos for `.hn`. The notebooks kept them as `98.n`,
   which never matched `98.HN`, so these points were dropped from CSPs and temperature fits.
2. **Atom names follow BMRB's nomenclature table** (`src/nmrawr/data/atom_nom.tsv`, the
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
4. **Each pair of peak lists is paired once** and the result mirrored; the optimal pairing is the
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
    peak lists of one series. The temperature notebook's loop collects points across all reference
    series before each fit, so loading two series together (such as with and without mannose)
    would mix them into the second series' fits.
14. **Intrinsic exchange rates are not rounded.** The HDX-NMR notebooks call
    pacilab/hdx-rates-mixtures, which rounds rates to 1e-6 /s and factors to 0.01 (rates change
    by up to about 2 %). `nmrawr.kint`, like `hxex.kint`, does not round; `tests/test_kint.py`
    checks it against the pacilab output with the rounding removed
    (`tests/golden/kint_reference.json`).

## Overlapped peaks and duplicated labels

Overlapped residues are separate peaks, whether entered as copies at one position (one way of
assigning a highly overlapped peak) or at nearly the same position. They count separately in
CSD, peak counts and CSPs.

A label used by more than one peak in one list is a different matter and is checked
(`nmrawr.checks.check_duplicate_labels`, logged by `load_peaklists`). Causes: a tryptophan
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

## To do

Candidates from the BARD1 IDR analyses (Dec 2026; scripts in
`/data/tuttle/nmrdata/BARD1/claude_analysis/`). Except where noted, none is designed yet; each
needs discussion first.

- **Re-centring a hand list on picked maxima** (`recentred_lists/recentre.py`). Mostly covered
  by `picking.recentre` (606f9ad):
  - it never moves two peaks onto one maximum;
  - it leaves a peak in place when no maximum above the threshold is near;
  - it notes why each peak that stays did not move.

  Comparison on the six BARD1 DNA-bound lists (141-216, IDRPROX, IDRDIST, each with dsDNA and
  bubble DNA; 358 peaks; threshold 5 x noise in both):
  - **Matching made no difference.** `recentre` gives a contested maximum to the nearest peak;
    the BARD1 script used optimal (Hungarian) matching. The lists have 11 contested maxima,
    and both gave the same results. Not worth changing unless a case turns up.
  - **Placeholders moved (the real gap).** The script never moved the owner's N-column-only
    peaks (placeholders or original positions for broadened residues, 38 in these lists).
    `recentre` moved 12 of them by more than one point, five by 2-3.9 points (141-216 bubble
    DNA: 144, 145, 146, 147 and 206). The threshold guard does not protect them: a maximum of
    another residue, or of the broadened peak's remains, is within reach.
  - **Reach.** `recentre` searches up to `radius` = 4 points along each axis; the script used
    3 points of combined distance. So `recentre` also moved four strong peaks that the
    script had kept (141-216 dsDNA 196, 200 and an unlabelled peak; bubble DNA 199), each by
    about 0.01 ppm ¹H and 0.04-0.11 ppm ¹⁵N onto a free maximum (SNR 54-384). These look like
    correct re-centrings; they show that the default reach decides how far a hand position
    may be off before it is trusted rather than moved.

  What remains:
  - **Fixed peaks:** a way to keep chosen peaks in place whatever is nearby, for
    placeholders and deliberate positions. The BARD1 script chose them by the owner's
    label-confidence convention, which is specific to the owner and must not go into
    nmrawr. The library needs a general mechanism: an `ids` set to skip, or a per-peak
    flag that the GUI can set and that is saved with the list. Built (16 Dec 2026): a per-peak
    flag (`PeakList` column `fixed`), saved in NEF (GUI.md, "Peak lists", "Fixed peaks").
  - **Reach:** decide the default `radius`, and whether it should be per axis (as now) or a
    combined distance.
- **Chaining transfers through a titration** (`124-270/idr124.py`): transfer the reference
  assignments to the first point, then each point from the previous one, so that large total
  shifts are followed in small steps. This overlaps with the tracker; decide whether it belongs
  there or in `transfer`.
- **Raw labels in `TransferResult.peak_table`:**
  - The problem: `peak_table` writes `label_h_raw`/`label_x_raw` from the source. A source made
    with `make_table` from a `label` column alone has empty raw labels, so the output peaks are
    silently unlabelled. This happened with a BMRB table built by hand; `io/star.py` fills
    `label_h_raw` and is not affected.
  - Fix options: `make_table` fills `label_h_raw` from `label` when it is empty, or `peak_table`
    falls back to `label`, or it raises. Add a test either way.

Candidates from the FimH temperature checks (Dec 2026; scripts in
`/data/tuttle/nmrdata/FimH/HDX_NMR/Oct2026_600MHz/claude_analysis/checks/`, notes in its
`README_temperature.md`). None is designed yet; each needs discussion first.

- **Reading confidence back from tracked lists.** `TrackResult.peak_table` writes each link's
  confidence and source into the comment (`conf 0.30`, `placeholder (no peak found)`), and
  nothing in the library reads them back. A script that reads the `.xpk` files with
  `read_xpk` gets placeholders and doubted links as ordinary peaks. That happened in the
  temperature checks: about 10 % of the labelled entries in the FimH 800 MHz lists are below
  0.9, plus 5-21 placeholders per series. A reader option or a helper that restores
  `confidence` and `source` columns, with confident-only as the documented default for
  downstream fits, would prevent it.
- **Bruker acquisition metadata as checks.** `nmrawr.hdx` already reads the audit trails.
  The same pass could record, per expno:
  - `TE`, and `TE_RAW` where present;
  - `LOCKED` and `LOCKFLD`;
  - VT gas flow from `vtc_pid_settings`.

  It would warn when a series was recorded unlocked or `LOCKFLD` moves within it. In the FimH
  data this would have flagged:
  - two 2023 HDX runs recorded unlocked;
  - a run whose field offset settled over its first 2.5 h, when it also drifted in ppm;
  - the 600's calibration periods, which show as a fixed `TE` per period (298.0228, 298,
    298.0143). That 600 records the set value through its calibration, not a reading; the
    800 records a reading.
- **Processing from raw data** (possible only; NMRawr reads processed spectra).
  `temperature_survey/ube2w_proc.py` builds the `bruk2pipe` arguments from `acqus`/`acqu2s`
  and sets phases per spectrum:
  - 1H: the angle of the complex integral of the first t1 increment over 6-10.5 ppm;
  - 15N: a grid on the thresholded 2D sum.

  It phased all 27 UBE2W HSQCs (600 and 800) consistently. At most this becomes processing
  advice next to the "phase on the D2O series" lesson, or a check of a user's phases.

## Open questions

- None at present.

## Notes

- **PyMOL colour names are per script (fixed Dec 2026).** `write_pymol_script` used to name
  its colours `nmrawr_c0`, `nmrawr_c1`, ... . PyMOL's `set_color` redefines a colour
  *everywhere it is already in use*, so running several of these scripts in one session (one
  per sample, which is the normal way to compare samples on structures) left every object
  painted with the last script's palette. The colours are now named after the selection, with
  a `color_prefix` argument to override; the colour bar and the structure still match, since
  only the names changed. Found while building the FimH sessions in
  `/data/tuttle/nmrdata/FimH/structure_sessions_Dec2026`, where WT + Man appeared the least
  protected of the 2023-24 HDX runs when its own table makes it the most. Covered by
  `test_pymol_colour_names_are_per_selection` and, in PyMOL itself,
  `test_two_scripts_in_one_session_keep_their_colours`. A lesson for anything else that emits
  PyMOL: named settings are global, so a script that defines one must assume others run beside
  it. (Incidentally, `b` cannot be used as an object name: it is PyMOL's b-factor operator and
  breaks every selection built from it.)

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

  Status (Dec 2026): `nmrawr.transfer.transfer_assignments` (feature 1). Expected positions
  from the source (renumbered by an optional map; residues it leaves out are not transferred),
  one optimal assignment of the target's peaks with the tracker's cost, a confidence per
  transfer from how much worse the best assignment gets without it, and a referencing offset
  and spread estimated from the confident transfers (`spread="auto"`); `spread_scale` loosens
  residues known to differ otherwise. `TransferResult.peak_table` labels the target's peaks (a shared
  peak is listed once per residue). Results against the target hand lists (peaks picked at 5 x
  noise; scorable = hand peak on a picked peak):

  Sites (`nmrawr.sites`): where the target's sequence differs from the source's (deletion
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
  `/data/tuttle/nmrdata/HDX-NMR/hUbi/HDXNMR_hUbi_16apr2026.ipynb`; FimH
  `/data/tuttle/nmrdata/FimH/HDX_NMR/hdxnmr_project_analysis.ipynb` (2023-24 runs). Intrinsic
  rates: `hxex.kint` (`~/projects/hxex`), ported from pacilab/hdx-rates-mixtures (local copy
  `/data/tuttle/nmrdata/HDX-NMR/hdx-rates-mixtures`, which the notebooks import).
- Relaxation: `/data/tuttle/nmrdata/FimH/Pearl_T1_T2_CPMG/FimH_T1_T2_analysis.ipynb`,
  `/data/tuttle/nmrdata/analyze_nvj_rates.ipynb` (Jul 2025).
- BMRB: `/data/tuttle/nmrdata/pybmrb/pybmrb_to_xpk.ipynb` (Aug 2026).
- Test data: FimH temperature series `.../15NK12LD/` (peak lists, `.nv` and NMRPipe spectra);
  titrations `/data/tuttle/nmrdata/titrations/GCN4_ABD1` and `/data/tuttle/nmrdata/ABD1_cAD/15Nhsqc`.
