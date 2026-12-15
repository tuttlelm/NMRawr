# Tracker design (phase 2)

For review before implementation. Decisions already taken are in `PLAN.md` (phase 2, gaps);
this document is the design that follows from them.

## What it does

Given a series of 2D spectra in order (a titration, a temperature series), the tracker links
peaks into **tracks**, one per resonance, through the whole series. A track has, at every
point, a position and a height, and how it got them: a picked peak, a peak found by re-picking
near the prediction, a peak shared with other tracks (cluster), or a placeholder (no signal).
Every link has a confidence. Assignments, when a list at one point carries them, travel along
the tracks. Output: one peak table per spectrum, with the track number, the flags and the
confidence, writable as `.xpk`.

## What the data say

Checked on the owner's hand-assigned series before designing:

- **ABD1 + cAD titration** (8 points, 75 residues, assigned at every point): the 47 residues
  that move more than 0.05 ppm share one progress curve. Projected on its own free-to-bound
  line, each residue is 20%, 38%, 69%, 87%, 96%, 99% of the way at the successive points, with
  an interquartile spread of about 0.03, as one binding curve predicts. Paths are straight: the
  largest sideways deviation is a median 5% of the total shift (90th percentile 11%). Steps are
  uneven (the largest is between the third and fourth points).
- **FimH temperature series** (7 temperatures, 149 residues assigned at all): shifts are linear in
  temperature (median residual from a line in 1H 0.003 ppm), but 15% of the steps from one
  temperature to the next are longer than half the distance to the nearest other peak. Linking
  each spectrum to the next by proximity alone makes errors there; a model fitted to the whole
  series does not.

## Model

Two parts: a **progress** shared by all tracks, and a **local** prediction of each track from its
own neighbouring points. A straight line through the whole series is not assumed.

- **Progress** `g(i)` at point `i`: how far along its path each peak should be at each point,
  which matters because steps are uneven (in ABD1 + cAD the largest step is between the third
  and fourth points). Two kinds:
  - **shared, estimated** (the default for a ligand titration): the fraction bound, common to all
    tracks of a single binding event, estimated robustly from the tracks that move most. Only
    the order of the points is needed.
  - **the series variable itself** (temperature, pH, or given concentrations): used as `g`
    directly. This is the choice for pH series, where each titrating group follows its own
    curve with its own pKa, so no single progress is shared; local interpolation in pH needs only
    that the steps are small. Temperature series can use either.
- **Series values** per spectrum (temperature, pH, protein and ligand concentrations) come from
  the user or from NMRViewJ `.par` properties (`protcon`, `ligcon`). What is needed depends on
  the analysis (decided with the owner):

  | analysis | needs |
  |---|---|
  | tracking and CSPs | the order of the points only |
  | intensities | protein concentration (dilution); taken as constant, with a note, when not given |
  | binding (Kd) fits | protein and ligand concentrations (required) |
  | temperature coefficients | temperatures (required) |
  | pH titrations (pKa fits) | pH values (required) |
- **Prediction** of track `k` at point `i`: interpolation in `g` between the track's nearest
  linked points before and after `i`; at the ends of the series, extrapolation from the last
  two points. Paths may curve: only the stretch between neighbouring points is taken as
  straight, which holds for small steps. Leave-one-out on the hand-assigned series (each interior
  point predicted from the others):

  | series | model | median error | 90th percentile | error > half the distance to the nearest other peak |
  |---|---|---|---|---|
  | ABD1 + cAD | one line per track | 0.0030 | 0.0105 | 2.4% |
  | ABD1 + cAD | interpolation between neighbours | 0.0028 | 0.0075 | 1.3% |
  | ABD1 + cAD | local quadratic (4 nearest points) | 0.0035 | 0.0108 | 2.0% |
  | FimH | one line per track | 0.0032 | 0.0106 | 9.0% |
  | FimH | interpolation between neighbours | 0.0019 | 0.0061 | 8.1% |
  | FimH | local quadratic (4 nearest points) | 0.0018 | 0.0064 | 8.1% |

  (combined shift in ppm, 15N / 5). Interpolation is the default; a quadratic gains nothing on
  these series. The remaining FimH cases are crowding, not curvature: predictions good to about
  0.002 ppm in places where peaks are closer than that, which is the cluster case below.
- **Line through the whole track**: used only to start (the first links) and as a diagnostic.
  Each track reports its curvature (largest sideways deviation from the end-to-end line,
  relative to the total shift) and how far its own progress departs from the shared one (a
  second binding site, a multi-state system). Such tracks are flagged, not forced: prediction is
  local in any case. Where a curved track has large steps or a long gap, the interpolated
  prediction is less certain, and its search radius and confidence take that into account
  (the uncertainty grows with the distance in `g` to the nearest linked points).

Positions are kept in each track's own frame: true shifts where the seed's fold is known.
Peaks are compared at the image the prediction's fold gives, or across the window edge at an
extra cost (`nmrtools.folding`). So a peak that moves across the window edge is followed, and
the spectra of a series may have different spectral widths. Linking a picked peak to a track
whose fold is known sets the peak's fold. See "Folding and spectral widths" under "Status".

## Algorithm

All spectra take part at every step; no spectrum is linked only from its neighbour.

1. **Pick** every spectrum at a series threshold (default 5 x noise; 3 x near predictions in step
   7; both starting points to be tuned on the tests), excluding bands the user
   names (water).
2. **Seed** tracks from a reference point: the assigned list when there is one (at any point
   of the series, not necessarily the first), else the picked peaks of the chosen reference
   spectrum. Assigned peaks closer than the resolution (about a line width), or several labels
   on one picked maximum, start as one **cluster**.
3. **Initial links**: optimal one-to-one pairing between neighbouring spectra (the CSD pairing,
   `compare.pair_peaks`), outward from the reference, with a distance cut-off so that far pairs
   are left unlinked rather than forced.
4. **Fit** the progress `g` from the links (and each track's end-to-end line, for the
   diagnostics).
5. **Re-link** every spectrum against the predictions of all tracks: one optimal assignment of
   picked peaks to tracks per spectrum (Hungarian), with costs from the distance to the
   prediction scaled by the spread of the fits, an option "no peak" for each track (cost of a
   gap), and an option "new track" for each peak. Because the predictions come from the whole
   series, this uses the points before and after, not just the previous one.
6. Repeat 4-5 until the links stop changing (a few rounds).
7. **Re-pick near predictions**: a track with no peak at a point is searched for a local
   maximum within a small radius of its prediction, down to a lower threshold (default 3 x
   noise). At 3 x noise a whole spectrum has hundreds of noise maxima, but a small window around
   a prediction holds few, and the result is marked re-picked with its lower confidence.
8. **Placeholders**: still nothing found, the track gets a placeholder at the prediction with
   the spectrum's value there (noise level), as decided.
9. **New tracks**: picked peaks left over that persist over several points form tracks of their
   own (peaks that appear: the bound state in slow exchange, a peak leaving a cluster when the
   cluster was not known, peaks above threshold only part of the way). Seen in only one or two
   spectra, they are listed as unlinked.

## Clusters (overlap)

As in FuDA, overlapped resonances are handled as a group. At each point, tracks whose
predictions lie within the resolution of each other form a cluster, and the cluster as a whole
is assigned one picked peak (step 5 assigns clusters, not single tracks). Members keep their own
predicted positions; the shared peak gives the cluster's position and height. When the
predictions separate beyond the resolution, the cluster splits and each member needs its own
peak (a branch); when they converge, tracks merge into a cluster. In the ABD1/cAD lists this
covers 226, 227 and 236 on one maximum from the 1:2 point on, and the pairs 182/189 and
173/217.

Separating the heights of a cluster's members (for intensity analysis) needs line-shape
fitting, which is not part of this phase: a cluster's height is reported for all of its
members, flagged.

## Confidence

Per link, the probability of the chosen option among the alternatives near the prediction:
each candidate peak, and "no peak", is scored by a Gaussian likelihood of its distance from the
prediction (spread estimated from all tracks, widened with the distance in `g` to the track's
nearest linked points), and the scores are normalised. A link is
uncertain when another peak is almost as likely, or when "no peak" is. Lowered for re-picked
peaks (by their signal-to-noise) and for tracks flagged as not fitting the shared progress.
User-confirmed links have confidence 1 and are kept fixed in later refits. Optionally, hand
lists at some points of the series are taken the same way: their peaks fix the links of the
tracks they carry at those points (by label, or by position for unlabelled peaks). The GUI lists
links below a threshold for checking.

Intensity doubt (`intensity_doubt`, on by default; Dec 2026). Two checks from peak heights,
applied before the doubt is carried outward from the reference; neither changes a link:
- A link to a weak peak is capped at 0.3. Intensities are first scaled by each spectrum's
  median tracked peak (FimH 283K is about a quarter of 288K overall); a peak is weak below
  `weak_fraction` (0.25) of the upper quartile of the track's scaled intensities. Below 0.15
  of the track's median (unscaled), 12 of 13 links over FimH, nAD, ABD1 + cAD and cnAD were
  wrong; a step over 4 times the series' typical step separated less well (3 right, 7 wrong).
  The upper quartile, not the median, because a track can go to weak peaks at most of its
  points (FimH WT + mannose 3, Oct 2026: +20 ppb/K from weak peaks at 5 of 7 points, the
  median itself weak); unscaled, the upper quartile doubted 106 right FimH links.
- Over a run where a track's peak is shared, the peak's intensity (relative to the run's point
  nearest the reference, and to how unshared peaks change between the same points: median log
  ratio, spread from the 10-90% range so broadening binders count as ordinary) is compared with
  all members staying and with one of m leaving ((m-1)/m). Every member is doubted, as the
  check cannot tell which left. nAD 4/90: the shared peak keeps 1.67-1.75 of 90's free
  intensity at ratios 9.9-5.0 and falls to 0.93 by 0.57, while unshared peaks keep 0.92-0.99;
  4 and 90 drop from 0.98-0.99 to 0.00 from ratio 2.1 (90 leaves at 3.1, unpicked; 3D-confirmed).
  It also catches nAD 94 on 80's peak without the shared-path check.

Effect (intensity doubt off -> on; wrong / right by the hand lists):

| Series | wrong > 0.9 | wrong > 0.5 | right < 0.5 | right > 0.9 |
|---|---|---|---|---|
| FimH | 7 -> 6 | 20 -> 14 | 24 -> 30 | 957 -> 951 |
| nAD + ABD1 (90 not scored: no picked hand peak) | 3 -> 3 | 3 -> 3 | 17 -> 23 | 381 -> 375 |
| ABD1 + cAD | 5 -> 5 | 9 -> 9 | 14 -> 15 | 479 -> 479 |
| cnAD + ABD1 (3 hand points of 9) | 3 -> 0 | 5 -> 2 | 11 -> 16 | 163 -> 154 |
| cnAD with anchors | 0 -> 0 | 2 -> 2 | 19 -> 22 | 154 -> 150 |

The right links that lose confidence are mostly the other members of a shared peak that lost a
member (nAD 4 with 90; nAD 65, whose partner 68 sits off any picked peak in the hand list) and,
on cnAD, shared peaks in the binding region; cnAD's many doubted links at unscored points are
where that series is least reliable.

## Exchange regimes

- **Fast**: the model above.
- **Intermediate**: peaks broaden and may vanish mid-series and return; interpolation across the
  gap, between the points where the peak is seen, predicts where it returns, re-picking looks there at a lower threshold, and placeholders
  fill what remains.
- **Slow**: the free peak fades in place while the bound peak grows elsewhere. The tracker gives
  a fading track (placeholders once gone) and a new track that appears; pairing the two (from
  the opposite intensity changes) is phase 4, as planned.

Intensity is not used to link peaks for now (Dec 2026), but it is kept as a future
consideration for careful, selective use. Through a titration it is an outcome, not a constant:
shifting residues broaden with kex and Δω (and with the bound state's relaxation), and in slow
exchange a peak that does not move fades as its population falls whatever its Δω, so a simple
rule (a shared peak's intensity halves when a member leaves) does not hold. What may hold
(owner: used when assigning backbones and titrations by hand) is that intensity changes
correlate locally in sequence, as the progress profiles do (GCN4: by binding region): a
track's intensity profile compared with its sequence neighbours', for tracks that carry
assignments. Intensities are recorded per link (placeholders: the spectrum's value at the
predicted position) for the owner's intensity analyses, which must not inherit assumptions
from the linking.

Fast movers. Binding residues move far more per point than the rest (nAD + ABD1: the 90s step
0.07-0.23 ppm per point where the typical step is 0.005), so a single step scale makes the
tracker keep them on a static neighbour's peak or leave them without one. The scale of the
large moves is visible without assignments in the end-to-end CSD: its 90th-95th percentile
(0.27-0.51 ppm on nAD and cnAD + ABD1) matches the large moves of the hand lists (0.19-0.54);
its extremes do not (optimal pairing pairs the largest movers with nearer peaks, and unmatched
peaks across the spectrum).

Built as an option (`fast_scale="auto"`, Dec 2026): a broad component (weight 0.05) added to
the link cost, as wide as the 99th percentile of the end-to-end CSD times the progress since
the track's nearest linked point; links are allowed wherever they cost less than no peak; runs
of unclaimed peaks (offshoots) may step 3 such widths. Results (agreement, wrong with confidence
> 0.9), off -> on: ABD1 + cAD 97.2% (8) -> 97.7% (1); nAD + ABD1 moved hand peaks 89.2% (4) ->
90.6% (6), unmoved 99.4% both; cnAD with anchors 78% -> 86% (0 both); cnAD at 0.28 76% (2) ->
74% (1); FimH from 298K 96.1% (7) -> 95.2% (9), assignment-free 96.7% (8) -> 95.8% (9). It
helps titrations with binding regions and slightly hurts a series where every residue moves a
little and evenly (FimH temperature), so it is off by default. On nAD it brings 95 (first step
0.14 ppm) onto the hand peaks at 6 of 7 points and stops 65 following 97's peaks; 98 improves
early.

Not solved: 94 (shared with 80 in the free spectrum), 90 (with 4) and 97 stay on the shared
peak although a run of unclaimed peaks leads away along the hand path (94: peaks at every
point). Leaving costs about 40 in path cost, staying 6 (sharing 1 per point): the run is judged
rough because 94 does not advance evenly in the shared progress (it moves early, as GCN4's
binding regions do). Tried and not adopted (Dec 2026): (1) letting a residue's own
progress lead or lag the shared one in every path cost (error along the local direction up to
half the span, across it only the spread): following 94's hand peaks then costs 0.9 against 6
for staying, and 97 comes right, but the same leniency weakens the smoothness that keeps other
tracks right (FimH 96.1% -> 96.0% with 7 -> 7 confident errors, cnAD 76% -> 71%; with fast
movers FimH 12 confident errors); (2) growing branches from shared tracks through unclaimed
peaks and replacing links: runs built by nearest distance wire 94's run to wrong continuations,
and branches over whole remainders lowered nAD agreement to 84.5%.

Adopted instead, as doubt only (`doubt_shared`, on by default; changes no link): for each run of
2 or more points where a track is on a shared peak or has none, the best other path over the
run is grown from its last firm point (or seed), each step within 3 x the end-to-end scale x
progress, at each point the peak with the lowest link cost against the path's own
extrapolation (along/across as in (1)) plus a credit of 1 for a peak no track claims and the
sharing cost for one another track holds. Staying (path, sharing, no-peak costs) against that
path, with the along/across metric for both, gives the probability of staying, which caps the
run's confidence. On nAD + ABD1 94 drops from 0.81 to 0.05 at every point after the free
spectrum (95 and 98 to about 0); 90 is not caught, since its peaks are not picked after 3.1
(broadened), so no other path exists. Cost and gain (confident errors; correct links flagged),
without -> with: ABD1 + cAD 8 -> 5, 27 -> 37; nAD + ABD1 5 -> 3, 20 -> 33; FimH 7 -> 7, 26 ->
35; cnAD at 0.28 2 -> 2, 7 -> 10: about 7 more links to check per confident error caught.
Runs of 3 or more (fewer false alarms on FimH) miss 94. With fast movers on, 94 and 97 sit on
unshared wrong peaks, which this check does not examine.

Extended to every track (from each firm point outward, where the other path explains at least
one leftover peak; tried Dec 2026, not adopted): with the lenient along/across metric correct
links flagged rose to 351 on FimH and 172 on nAD for 4 confident errors caught; with the strict
metric about 27 more flags for 1 more error, and it did not catch 94 or 97 with fast movers on.
Leftover peaks are common (side chains, artefacts, peaks not in the hand lists), so a path
through them often competes with a correct one.

Leftover tracks (`leftover`, on by default): runs of peaks no seeded track claims, linked
between neighbouring points (within twice the typical step or the resolution), at half the
points or more (at least 3), become unlabelled tracks after the seeded ones (source
"leftover", confidence not assessed); `peak_table` leaves them out unless asked. On nAD + ABD1
35 such tracks (214 peaks), FimH 58 (341), ABD1 + cAD 43 (307); nearly all their peaks are not
in the hand lists (side chains, artefacts, unlisted peaks). The few that are show where a
residue's peaks went: ABD1 182 stays on a shared peak with confidence 0.92 while its own peaks
from 1:1 on (7.319/117.30 to 7.316/117.11, as in the hand lists) form leftover track 115; nAD 98
once.

What leftover peaks are (by position): FimH 74% and ABD1 84% side-chain NH2 pairs; nAD 20%
NH2 and 45% on the 1H line of a much stronger peak (t1 ridges of a disordered protein's
intense, sharp peaks). The track summary now marks leftover tracks: `kind` "NH2" for two
tracks that look like one Asn/Gln NH2 through the series (one 15N within 0.15 ppm, 1H 0.3-1.2
ppm apart, in the NH2 region, at three quarters of their common points; `pair` names the
other), "ridge" for those whose peaks the picker mostly flagged as possible t1 ridges (links
carry the picker's `ridge` flag, and `peak_table` adds it to the comment). Leftover tracks:
nAD 35 (3 NH2 pairs, 7 ridge, 22 other), FimH 58 (15 pairs, 28 other), ABD1 43 (14 pairs, 15
other); the "other" ones are where missing residues or a lost track's peaks would show.

NHD isotopomers (D2O in the buffer): beside many NH2 peaks the picker takes a peak at the same
1H, upfield in 15N (FimH: 103 of 192 NH2 peaks, -0.52 ppm, 0.15 of the intensity; nAD 24 of 42,
-0.53, 0.03; ABD1 57 of 208, -0.57, 0.85, which is not the usual NHD ratio and is open). The two
NHD peaks of one group look like an NH2 pair themselves, so they are found first: `kind` "NHD"
(`pair`: the NH2 track) for a weaker leftover track at the same 1H (0.02 ppm), 0.4-0.8 ppm
upfield of an NH2-region track. Now FimH 58 leftover tracks: 22 NH2, 17 NHD, 19 other; ABD1 43:
26 NH2, 2 NHD (its upfield partners are not consistently weaker), 15 other; nAD 35: 4 NH2, 3
NHD, 7 ridge, 21 other. A seeded link on such a peak (`nhd`; confidence at most 0.5 outward)
must also be no stronger than twice the series' NHD/NH2 ratio: without that, FimH 114 (right
at every point) sat 0.6-0.8 ppm upfield of an NH2 peak only 1.3-1.5 times stronger and was
flagged; with it, no seeded link is flagged on these series.

The samples are usually 5-10% D2O (owner), so an NHD peak should hold f/(1-f) = 0.05-0.11 of
its NH2 peak's population. Heights per tagged NHD track do not keep to that: FimH 0.085-0.44
(median about 0.16), nAD 0.023-0.028, ABD1 0.50 and 0.55, with another ABD1 partner at 0.95
(dx -0.71, kept as NH2). The picked widths (half height) give no sign of narrower NHD lines,
as the loss of the geminal proton might suggest. NHD/NH2 width ratios, median over tracks:
FimH 0.89 in 1H and 1.22 in 15N, nAD 0.88 and 1.00, ABD1 0.98 and 1.01. Height × both widths
gives about the height ratio: FimH 0.17, nAD 0.023, ABD1 0.51. Read as f/(1-f), that is about
14%, 2% and 34% D2O. Overlap, exchange and the coarse 15N digitisation make the widths and
heights rough. So the rule takes no ceiling from an assumed D2O content: the leftover tag needs
only "weaker", and the backbone flag takes its limit from the series' own NHD tracks. ABD1's
0.5 is most likely not NHD. ABD1 (`nmrdata/abd1.seq`, 81 residues) has 21 Gln and 4 Asn, so
25 side-chain NH2 groups; about 20 are resolved in its NH2 region, stacked in 1H columns, so
another group's peak often sits at the same 1H 0.4-0.8 ppm upfield. An NHD pair shadows both
peaks of its NH2 pair at about the same ratio; another group matches only one. On FimH at
288K and 313K most partnered pairs have partners on both peaks at matching ratios (0.1-0.2);
on ABD1 most have a partner on only one peak, at ratios 0.25-1.5 that differ within a pair.
So ABD1's upfield partners are other Gln/Asn groups, and its two NHD-tagged leftover tracks
are probably such groups too (they stay leftover tracks either way).

Fixed alongside: when extrapolating, a prediction used the two nearest points on one side
even if the second was on a shared peak; now any shared point among those used switches to
the track's unshared points (neutral to slightly better on every series).

## Output

One peak table per spectrum (the usual columns, `peaklist` = spectrum name), plus:
`track` (track number), `cluster` (cluster number or NA), `source` (picked / re-picked /
cluster / placeholder / user), `confidence`, and flags on the track (`off_progress`,
`curved`). Labels from the seeding list travel with their tracks. `.xpk` output marks
placeholders and re-picked peaks in the comment field. A track summary table gives each track's
end points, total shift, curvature and departure from the shared progress; the progress `g` is returned with it (the input to
the binding fit in phase 4).

## Tests

1. **FimH temperature**, carrying the 298K assignments through the picked spectra: labels at the
   other six temperatures against the hand assignments (target: all links that the hand lists
   make between picked peaks; every error with lower confidence than the median).
2. **FimH, assignment-free**: tracks from picked peaks only, compared with the hand tracks.
3. **ABD1 + cAD titration** (hand lists at all 8 points): clusters (226/227/236), the fading peak
   234 (placeholders from 1:1 on), the peaks without signal (175, 196), and the shared progress
   against the values above.
4. **GCN4 cnAD + ABD1** (`cnAD_ABD1`, hand lists at ratio Inf, 4.8 and 0.28): assignments
   carried from free against the hand lists at 4.8 and 0.28. The consolidated titrations are
   at the top level of nmrdata; `nmrdata/titrations` has older copies (same spectra; its 0.28
   list is from Jan 2015, before 99 was moved 0.54 ppm).
5. **nAD + ABD1, ABD2, ABD3, ABD123** (`nAD_ABD*/hsqc`, hand lists at every point).
6. Synthetic series: crossing tracks, a track crossing the window edge (folding), a peak that
   vanishes and returns.

## Status (first implementation, `nmrtools.tracking`)

Built: seeds (assigned list or picked peaks of the reference), shared progress, local
prediction, per-point optimal assignment with gaps and shared peaks, re-picking near
predictions and placeholders (with spectra), fixed links, confidence, peak-table output.
Leftover peaks now form their own unlabelled tracks (step 9; see "Exchange regimes").

Not yet:

- Tracks made up mostly of placeholders are not flagged. An assignment-free run seeds a track
  from every picked peak, noise included.

**Folding and spectral widths** (Dec 2026; the owner: a limitation to fix, not a design choice).
The tracker used to refuse a series whose spectra have different spectral widths. A folded peak
appears at a different place in each width, and positions were compared as seen. It also could
not follow a peak across the window edge.

- **Frames.** Each track keeps its positions in its own frame. Assigned seeds, and seeds with a
  fold set, keep their true shifts; before, they were folded into the reference window. A peak
  is compared with a prediction at the image the prediction's own fold gives (`_link_costs`).
  It may instead be taken at its nearest image across the window edge, for `edge_cost` (4)
  more, when that is cheaper: the true shift crossed the edge.
- **Unassigned seeds.** Their fold cannot be told from spectra of one width, and need not be,
  since every image fits alike there. In a mixed series it is inferred at the nearest point
  of another width (`_infer_seed_folds`).
  - All seeds are paired with that point's peaks at their best fold, within 3 times the
    median nearest-peak distance between the two points.
  - A fold is inferred where only one fold reaches a peak.
  - A non-zero fold is inferred only where a chance match is unlikely (below 1%).
  - Otherwise the fold is left unknown (`fold` NA in `tracks`). Those tracks' links at points
    of another width are capped at `fold_doubt` (0.5), then carried outward.
- **Output.**
  - The links table gives positions as seen in each spectrum (the prediction too), plus
    `fold_x` where the track's fold is known.
  - `fold_rel` is the fold relative to the track's at the reference, at points with the
    reference's width. It is filled for every track, so a crossing of the window edge shows
    even without assignments. As by hand, a crossing tells the change of fold, not the fold;
    that needs an assignment or another width.
  - `fold` in the tracks table is the seed's true fold at the reference. Before this, an
    assigned seed showed 0 there whatever its fold.
  - `peak_table` gives true shifts with `fold_x`, `sw_x` and `top_x` set. Before, it gave
    folded assigned peaks at their seen position, which a peak table reads as a true shift.
- **Unchanged series.** On single-width series the links are identical to before for:
  - FimH from the 298K hand list;
  - ABD1 + cAD, which has eight links with folds;
  - cnAD + ABD1 with anchors.

  Two runs that do not settle moved slightly, through peaks at the window edges:
  - FimH assignment-free: 111 of 1827 links differ; 96.9% agree with the hand lists against
    96.7% before.
  - cnAD + ABD1 without anchors: 71 and 97 swap branches after sharing a peak. The end point
    agrees at 43 of 58 against 44, and both residues are now flagged (confidence 0) where
    before 97 was flagged and 71 was confident and right.

  cnAD's 24 ppm window has assigned residues just outside it, which the old frames could not
  carry across an edge. One near 82 ppm is folded twice and appears at either edge depending on
  a few tenths of a ppm.
- **Real mixed series** (Ubc6 180X WT, May 2025: 288K, 298K, 298K with a 44 ppm window against
  36 ppm, 308K; picked at 8 x noise).
  - From Karen's 298K list: 135 of the 136 assigned tracks with a peak in both 298K spectra
    land on the same peak (median 1.7 ppb). Residue 9 takes a neighbour 0.2 ppm away in 15N,
    flagged (0.31).
  - Assignment-free: 208 of the 370 seeds get fold 0 and agree between the two 298K spectra at
    203 of 208. No folds are inferred; this sample has none. The chance of a match a width away
    is 5% here, so a folded seed would be left unknown rather than inferred. The rest are mostly
    noise picks with no partner.
- **Tests.** All synthetic. They use a peak at 101 ppm, which is folded in a 34 ppm window and
  not in a 40 ppm one.
  - Assigned and unassigned seeds across a change of width. The 40 ppm point repeats the
    reference condition, as a "wide" HSQC does.
  - A fold left unknown, and doubted, where the other width has no peak.
  - A fold not inferred where the other width is three points away and a chance match is
    likely.
  - A peak crossing the window edge, with and without assignments (`fold_rel` shows the
    crossing in both).

Changes from the design, found on the FimH and ABD1 + cAD series:

- **Errors are heavy-tailed.** Hand-placed positions differ from the local prediction by a
  median 0.002 ppm, but by up to 0.05 ppm in a few per cent of cases, and the error does not
  grow with step size on FimH (it does for the largest steps of ABD1 + cAD). Link costs use a
  mixture (90% narrow, 10% five times wider); the spread also grows with the distance a track
  moves between its neighbours.
- **Each point is re-linked in turn**, using each re-linked point at once (outward from the
  reference): re-linking all points at once oscillated. The tracker stops when the links repeat
  an earlier state.
- **The seed is the position at the reference**, whatever the neighbours predict.
- **Near clusters, predictions use the track's own unshared points** (a quadratic in progress),
  because a shared peak's position says little about each member. In the path costs, points on
  a shared peak count only beyond the overlap distance.
- **Branch identities**: where two tracks meet and part, the branches on either side are swapped
  if that makes both paths smoother (never across the reference when the seeds are apart); the
  probability of the kept configuration is the links' confidence, about 0.5 for symmetric cases.
  **Offshoots**: free peaks forming a path next to a track on a shared peak are given to the
  member they continue best.
- **Overlap distance 0.02 ppm** (combined): half the line width (0.04, from the picked widths or
  the `.xpk` widths) tracked worse.

Results (carrying the hand assignments of one point through peaks picked at 5 x noise, scored
at every point where the hand peak lies on a picked peak):

| series | links correct | wrong with confidence > 0.9 |
|---|---|---|
| FimH temperature, from 298K (7 points, 149 residues) | 96.1% | 7 of 1038 (17 before doubt was carried along tracks) |
| ABD1 + cAD titration, from free ABD1 (8 points, 75 residues) | 97.2% | |
| FimH, assignment-free (tracks from the 261 peaks picked at 298K; scored by the hand labels of their starting peaks) | 96.1% (96.8% before the cheapest round was kept) | 8 (10 before) |
| GCN4 cnAD + ABD1 titration, free to ratio 0.28 (9 points), at 0.28 | 77.6% (45 of 58; 72% before) | 2 of 58 |
| the same, at ratio 4.8 (hand peaks moved from the free list) | 97.5% (95% before) | 1 |
| nAD + ABD1, from free nAD (7 points, 88 residues) | 88.7% moved, 98.2% unmoved | 4 moved (8 before), 1 unmoved |
| nAD + ABD2 (8 points) | 89.8% moved, 95.4% unmoved | 8, 2 |
| nAD + ABD3 (7 points) | 94.0% moved, 99.0% unmoved | 8, 0 |
| nAD + ABD123 (7 points) | 91.3% moved, 96.0% unmoved | 13, 2 |

(ABD2, ABD3 and ABD123 settle within 9 rounds, so keeping the cheapest round does not change them; "before" means before that change, Dec 2026.)

Hand lists may hold peaks that were never moved from the previous list (owner, Dec 2026: "some
peaks could have been left without moving and forward copying is possible"). A hand peak at
exactly the previous list's position is scored apart as "unmoved" (nAD + ABD1: 58 of 88 at the
first step, 15 at the last; cnAD at 4.8: 45 of 116). Every hand position lies on signal (median
S/N above 50), but a quarter to a third are more than 0.01 ppm from a picked maximum (shoulders,
overlaps, positions set by eye) and are not scored. In nAD + ABD1 the large disagreements are
in the binding region (90, 91, 94, 95, 97, 98, up to 1.6 ppm) and at 23, 49, 56, 65, 81 (mostly
flagged). Progress estimated, in equal steps, or as the ABD:AD ratio changes these results by
about 2 points either way.

**Doubt is carried along tracks**: a link's `confidence` is the lowest link confidence from
the reference out to it (each link's own is kept as `confidence_link`; a fixed link starts
afresh). Every link that was wrong with confidence above 0.9 on FimH lay on a track with a
doubtful link or a shared peak somewhere; crowding around the prediction did not mark them
(once a track is on the wrong path its prediction sits on the wrong peak). Carrying doubt
outward cut the confident errors from 17 to 7, and flags 26 of the 998 correct links for
checking (11 before).

The hand lists are not ground truth: 74 and 117 are swapped at 308K and 313K in the FimH lists
(confirmed by the owner); the tests correct for it. The progress estimated for ABD1 + cAD
(0, 0.20, 0.38, 0.70, 0.88, 0.96, 0.99, 1) matches the hand lists.

GCN4 cnAD (disordered, crowded) is the hard case: only 58 of the 116 assigned peaks of the end
list lie on a picked peak, 42 of the end-point links share a peak, and the tracker does not
settle within 15 rounds. Of its 16 disagreements with the hand list, 14 are flagged (most below
0.1). The estimated progress (0, 0.02, 0.06, 0.14, 0.18, 0.46, 0.74, 0.84, 1) lags the
ABD1:cnAD ratio, as weak binding would.

Settling (Dec 2026): FimH from the 298K assignments settles in 8 rounds; FimH assignment-free
falls into a 6-round cycle at round 31 (13 tracks, all but one from unassigned picks), with the
same score at 15 rounds; GCN4 never settles in 60 rounds: 25-35 of 116 tracks change every
round, two thirds of the changes a peak passing between tracks, in the points after the jump
in progress, and the confident errors at the end point go from 2 (15 rounds) to 4 (60).

Where the rounds do not settle, the cheapest round is now kept (every round costed with the final
progress and spread: path costs with anchors, the sharing cost, the cost of each point without a
peak), and each link's confidence is multiplied by the fraction of the rounds after the first
three that agree with it. Series that settle are unchanged. This removed about half of the
wrong-but-confident links (nAD + ABD1 8 to 4, FimH assignment-free 10 to 8) without lowering
agreement much. It does not make GCN4 independent of the round limit: between 15 and 30 rounds
228 of 1044 links differ (36 with anchors), and 20 of them are confident in one of the two runs
(10 with anchors at 30 rounds, 1 at 60). The rounds wander between arrangements that are each
consistent in themselves, and a run can only doubt the arrangements it visits. Next step if
needed: several runs from different starts, keeping the cheapest and doubting links that differ
between them.

Several starts (tried Dec 2026; `starts`, opt-in, default 1). Three starts:
- "reference": the usual first links, outward from the seeds.
- "steps" (estimated progress only): progress first taken from the steps between neighbouring
  points, the cumulative 90th percentile of their optimal-pairing distances.
- "ends": the seeds first paired with the end points' peaks in one assignment, so the points
  between are interpolated.

Each start is refined as usual. Runs are compared by total cost, each with its own progress
and the first run's spread.

The reference start was the cheapest on every series, by a wide margin. Costs (reference /
steps / ends):

| Series | reference | steps | ends |
|---|---|---|---|
| FimH seeded | 1242 | 1436 | 1790 |
| FimH free | 4332 | 4681 | 21307 |
| ABD1 | 940 | 1937 | 1767 |
| nAD | 1039 | 1269 | 3389 |
| cnAD | 2393 | 3614 | 6673 |
| cnAD with anchors | 2519 | 2698 | 4558 |

Run alone, each other start also agreed less with the hand lists: cnAD end point 0.76 /
0.64 / 0.59, FimH free 0.97 / 0.92 / 0.69. So the cost ranks arrangements the right way, and
the other starts do not find better ones: the links kept are unchanged on every series. GCN4
still depends on the round limit (end point 0.759 at 15 rounds, 0.776 at 30; ratio 4.8 0.975
and 0.925, with or without the extra starts).

As a doubt signal, the other starts help only where they offer a cheap alternative for a
single track. Doubting every link any start disagrees with removed most confident errors but
also many right links. The table counts wrong and right links with confidence above 0.9:

| Series | one start | any disagreement | per-track cost |
|---|---|---|---|
| FimH seeded | 7 / 957 | 1 / 878 | 1 / 937 |
| FimH free | 8 / 768 | 1 / 524 | 6 / 755 |
| ABD1 | 5 / 479 | 1 / 416 | 5 / 470 |
| nAD moved | 2 / 160 | 0 / 137 | 2 / 155 |
| cnAD end point | 2 / 34 | 1 / 26 | 2 / 33 |
| cnAD at 4.8 | 1 / 34 | 1 / 27 | 1 / 33 |
| cnAD with anchors, end point | 0 / 29 | 0 / 21 | 0 / 29 |

Per-track cost compares one track's path from another run against the kept one, with every
other track as kept (a peak another track holds costs the sharing cost), and doubts the
differing links by 1 / (1 + exp(-Δcost)). Only that rule is kept in the code. It helps FimH
from the assignments clearly, and little elsewhere, for about twice the run time.

Does the cost prefer the hand assignment? (Dec 2026.) This is the test that matters before
any search change. Method: fix the links to the hand peaks at the listed points (GCN4: ratios
4.8 and 0.28, without the peaks left where the previous list had them; nAD: every point), let
the other points refine, and cost both arrangements on equal terms (same progress and spread).

| Series | Tracker's own | Hand links fixed | Search or model? |
|---|---|---|---|
| nAD + ABD1 | 988 | 901 | search: the hand arrangement is cheaper (95 alone by 65) |
| cnAD | 2162 | 2531 | model: the cost prefers the wrong arrangement |
| cnAD + fast movers | 2113 | 2266 | model |
| cnAD + anchors + fast movers | 2375 | 2384 | about equal: a flat landscape |
| cnAD, own = 0.5 in path costs | 1606 | 1635 | about equal (1604 / 1591 on the hand run's progress) |

On GCN4 the tracks the cost holds against the hand arrangement are mostly the large movers
(123, 94, 65, 33, 121, 95, 88, 31). A flat or wrong landscape explains why the rounds wander
and why the result depends on the round limit. A better search cannot fix that.

Two more attempts at GCN4, not adopted:
- **Cost descent after the cheapest round.** At each point, the usual re-linking proposes
  changes in groups of tracks that pass peaks among themselves, and a group is taken only if
  it lowers the total cost. The links then settle (cnAD: 37 changed at 15 rounds), but the
  result still depends on the round limit (cnAD end point 0.759 / 0.776 / 0.793 at 15 / 30 /
  60 rounds; ratio 4.8 0.975 / 0.900 / 0.875). It finds the minimum nearest the cheapest
  round, and that round differs with the limit. Other series: unchanged, or ±0.01.
- **Per-residue progress in linking (`own`).** The along/across error of the doubt check was
  applied to predictions, confidences and every path cost: along the track's local path, the
  spread is hypot(spread, own × span). With own = 0.5, cnAD no longer depends on the round
  limit, but at a lower level: end point 0.690 at 15 and 30 rounds, ratio 4.8 0.975. With
  anchors 0.828 (0.862 without own). FimH 0.950 (0.961), nAD 0.869 (0.892), ABD1 0.972 with 9
  confident errors (5). own = 0.25 and 1.0 were no better overall.

What is left for GCN4 is information the positions do not carry: intensity along the
segments, a per-residue binding model fitted with the concentrations, or hand anchors at a
middle point.

Intensity, the same check (Dec 2026, not adopted). Two terms were costed on the free and
hand-fixed arrangements, both in log intensity with heavy-tailed costs:
- **Smoothness:** each track's log intensity against interpolation between its neighbours.
  Typical spread 0.03-0.05.
- **Sequence-local:** each track's intensity profile relative to the reference, against the
  median profile of residues within 3 in sequence (the owner's observation from manual
  assignment).

Both prefer the tracker's arrangement over the hand one. nAD: smoothness 1293 against 1455,
sequence 1002 against 1113. cnAD: smoothness 1447 against 1839, sequence 1240 against 1368.
At the hand links that differ from the tracker's, the hand peak is usually the weaker one
(median 0.55 of the tracker's peak on nAD, 0.70 on cnAD): binding residues broaden, and the
tracker holds tracks on strong, static peaks. The sequence term at those links only:
nAD favours the tracker at 6 of 7, cnAD splits 5 / 5. So intensity used this way favours
staying put, the same bias the position cost already has.

Cluster intensity (a possible future signal): a shared peak should hold about the summed
intensity of its members, scaled by the series' typical change. FimH clusters hold a median
0.90 of that (quartiles 0.76-0.98); nAD's 0.61 (0.51-0.82), too noisy with broadening to
tell a member that left.

Anchor spread from the data (Dec 2026, not built). Best case first: spreads per template
taken from the cnAD end list (σ 0.010 for nAD, 0.031 for cAD, against the default 0.03 for
both). End point 0.828 / 0.862 / 0.897 at 15 / 30 / 60 rounds, against 0.862 / 0.845 / 0.845
with the default: within the round-limit noise. An estimate from the data can do no better.

The owner's spectrum checks (Dec 2026; `plots.plot_track_region` draws one region of every
spectrum in its own panel, `plots.plot_track_overlay` overlays them (or the whole spectrum) in the
owner's NMRViewJ style: one colour per spectrum from an ordered palette whose neighbours
contrast (blue for the coldest, light blue, teal, green, black, yellow, salmon, red for the
hottest), tight contours from
5 x noise by 1.2 up to each peak's top so peaks are drawn solid, each track as a line through
its peaks and the hand path dashed; the owner follows peaks in the overlay, the panels are for
seeing one spectrum alone):
- **FimH 52 / 125.** Resolved at 283K; merged at 288-293K. The hand list puts 52 at the upper
  peak (8.345 / 123.74) and 125 at the lower (8.32 / 124.18). Their 298-313K paths, run back
  to 283K, put 125 near the upper peak (about 8.37 / 123.6) and 52 at the lower (8.32 /
  124.15), as the tracker has them. This looks like a swap in the 283K hand list, as 74/117
  were at 308K and 313K; owner to confirm. The tracker's confidence there is 0 (carried
  from the merge).
- **FimH 9 / 46.** (Corrected: an earlier note here said the hand lists have one broad peak at
  every temperature; they have two, merged only at 293K, where the paths cross.) Below 298K
  the tracker sends 9 to weak peaks at 112.8-116.9 ppm (2 ppm per 5 K, not a backbone amide's
  motion), once with confidence 0.51-0.66; with the intensity doubt these links are at most
  0.3. At 303-313K the tracker swaps 9 and 46 against the hand lists, giving 46 a path
  monotonic in both shifts (7.852 / 118.84 at 283K to 7.736 / 117.91 at 313K) where the hand
  path turns back in 15N, as for 52/125: ambiguous at the crossing, for the owner to check.
- **nAD 90 / 91.** From ratio 3.1 the hand list moves 90 (8.31 → 8.17 in 1H) into 46's peak
  and then 65/68/86's; it is never picked on its own (48-98 × noise at the hand positions, in
  other peaks' tails). The 3.1 and 2.1 lists have it at exactly the same position. The tracker
  keeps 90 on its free peak, shared with 4, at confidence 0.99. That is wrong by the hand
  list, but the score does not count it (no picked peak at the hand position). The doubt
  check does not fire: staying costs 6.0 (sharing), the best other path 38, and the hand path
  itself 13 even unshared. 91 (8.25 / 121.2 → 8.43 / 122.4) passes through the 4/90 peak and
  into 59's; the tracker leaves it behind with confidence 0 (flagged).
  The bound end is confirmed by the 3D set on nAD + ABD1 (`nAD_ABD1/600`, CBCANH and
  CBCACONH, plus 500 trHNCO and TOCSY-N; its HSQC lists sit nearest ratio 0.57, median 0.022
  over 29 moving residues): 90 at 8.17-8.20 / 121.78-121.81, 91 at 8.44-8.45 / 122.26-122.43,
  residue 4 separately at 8.31 / 121.79, as in the 0.57 hand list. 89-91 (Leu, Asp, Asp) have
  near-identical CA/CB, so the walk rests on its ends: 89's i-1 is Glu 88 (56.95 / 30.44),
  and Ala 92's i-1 CA (56.6) matches the 8.445 peak's own CA (56.1), not the 8.199 peak's
  (54.6), so 90 and 91 are not swapped. The tracker's 0.99 link of 90 to 4's peak at the end
  is therefore wrong; the hand list's 3.1 and 2.1 positions (identical, probably carried
  forward) are not checked by the 3D. BMRB has free GCN4 tAD 1-134 only (27207) and the
  bound GCN4 101-134 (18244), so nothing for 90 bound. The cnAD lists hold 91 at one
  position at all three points (and 89/90 at 4.8 equal to Inf): carried forward, not a sign
  that 91 stays in cnAD.

Joining segments across the middle (tried on GCN4, Dec 2026, not adopted). Steps are small
over points 0-4 (progress 0-0.18) and 6-8 (0.74-1) and large across point 5, so segments were
tracked from each end (the far one from picked peaks, unlabelled) and joined by one assignment.
Joined on a straight line in the shared progress: 27 of 58 end-point links right (current
tracker 42). The correct joins fit that line badly (residuals 0.01-0.25 ppm against a
prediction spread of 0.002), and each residue's own progress at point 4 ranges from about 0 to
0.96 where the shared value is 0.18: in GCN4 the residues do not share one binding curve (more
than one site or mode), so the shared progress predicts nothing across the jump. Joined on
collinearity alone (each track its own progress): 2-3 right, since two short segments that
hardly move fit some line whatever the pairing. With equal steps in place of the estimated
progress, the current tracker gets 44 of 58 and stops in 13 rounds (estimated: 42, does not
settle). What could still tell joins apart: intensity and line width along the segments, and
the peaks of the middle point.

Why (owner): cnAD is a fuzzy binder with several regions that bind the ABDs; Kds probably
cluster by sequence region, and a two-state model may not fit. The 15 GCN4 tracks that agree
with the end-point list and move more than 0.05 ppm bear this out: their own progress at each
point (fraction of the way along their end-to-end line) groups by region (45-71 slow, about
0.15 at point 4; 74-83 about 0.4; 105-112 nearly saturated by point 5; 122-131 about 0.3 at
point 4 and 0.53 at point 5). Residues within 4 in sequence differ by 0.10 on average, residues
further apart by 0.22. Paths are close to straight (largest sideways deviation mostly under
0.1 of the length; 88 is 0.28), but some profiles are not monotonic (105 overshoots to 1.1, 88
turns back), as more than two states would give. These are tracks the tracker already gets
right, so they are the easier ones; 94, 96, 121 and 123 are not among them.

The halves as templates (owner: nAD and cAD are the N- and C-terminal halves of cnAD, and their
shifts resemble those of the whole). cAD + ABD1 (`titrations/cAD_ABD1`, 2009, free and 3x ABD1
lists) against cnAD (free and ratio 0.28), 28 residues in all four lists: free shifts agree to
0.011 ppm (median, after a 0.013 ppm 15N offset); the free-to-bound changes correlate in size
(r = 0.99, cAD's 1.13 times larger), and 19 of the 24 that move more than 0.03 ppm point within
30 degrees of each other. cnAD free + cAD change / 1.13 predicts the cnAD end position to 0.026
ppm (median; 0.016-0.046 for the large movers 121-124, whose nearest other end-list peak is
0.18-0.42 ppm away); the nearest end-list peak is the right residue for 21 of 28. So a related
series can give a track an expected end position (an anchor with a spread), which is what the
joining lacked.

**Anchors (optional mode, Dec 2026).** Not a general approach: it suits systems whose parts
behave much as they do alone, as the owner put it: other IDPs, structured systems with flexible
linkers, domains joined flexibly. `track_series(..., anchors=...)` takes expected positions of
labelled tracks at some points (`label`, `peaklist`, `ppm_h`, `ppm_x`, optional `spread`,
default `anchor_spread` = 0.03 combined ppm); `anchors_from_template(seeds, start, end,
peaklist, factor, spread)` makes them from a related series (seed position plus the template's
change for the same label, so referencing offsets cancel). An anchor is a soft observation:
combined with the track's prediction at its point (inverse-variance), standing in for
interpolation where the track is not linked, and counted in path comparisons (swap tests,
offshoots), so it never fixes a link. `anchors_from_template` also takes a residue `mapping` (a template
numbered differently) and `sites` where the constructs differ (mutations, ends, junctions;
`nmrtools.sites`): anchors within 4 residues get 4 times the spread. On cnAD a site at 100.5
(nAD's end) loosens 4 anchors and changes the end-point score within noise (79% against 81%,
no confident errors either way).

On cnAD + ABD1, anchors at ratio 0.28 from nAD + ABD1 (2014, free and 0.57 lists; 88
residues) and cAD + ABD1 (2009, free and 3x lists; 28 residues), factor 1: end point 81% (47
of 58; 72% without), confident errors 0 (2 without); every remaining disagreement has
confidence below 0.8. Against the end list (diagnosis only), the nAD template is off by 0.012
ppm (median) and the cAD one by 0.036. The result moves between 76% and 85% for spreads of
0.01-0.05 without a trend, because the tracker does not settle on this series (the result
depends on where it stops); the median distance from an anchor to the confidently linked peak
there (about 0.015) could set the spread from the data once the refinement settles. A step in
a track's own progress cannot be interpolated: the point just before it is placed between its
neighbours and can join a neighbouring peak, flagged (synthetic test).

Known weaknesses, all where peaks overlap:

- A track whose peak is a shoulder at the reference (no picked maximum) can start along a
  neighbour's path and stay in that cluster while its own peaks go unclaimed (FimH 108 from
  293K down): sharing costs little in path smoothness, so a wrong cluster is a local minimum.
- A peak that fades next to another can be absorbed into that peak as a cluster instead of
  becoming a placeholder (ABD1 234 from 1:1 on; low confidence only at the last points).
- Which member of a cluster takes which branch is decided by path smoothness alone; intensity
  and line width are not used yet.

## First use: FimH temperature series, Oct 2026

Four 800 MHz series (WT, WT + mannose, L34K, L34K + mannose; 278-313K in 5 K steps, then a
repeat at 298K), reprocessed with carriers per temperature (the first processing used one
carrier for all, so peaks drifted downfield on heating). No hand lists: seeds are the owner's
reviewed 600 MHz lists (`GtoP_analysis/reviewed_pklists_01july2026`) transferred onto each
series' 298K spectrum (`transfer_assignments`), then tracked from 298K both ways.

| | WT | WT + mannose | L34K | L34K + mannose |
|---|---|---|---|---|
| reviewed labels / transferred with confidence >= 0.9 | 152 / 145 | 152 / 146 | 149 / 142 | 149 / 147 |
| offset reviewed -> 800 MHz (1H / 15N ppm) | -0.037 / -0.01 | -0.038 / -0.01 | -0.034 / 0.00 | -0.040 / -0.01 |
| links below 0.5 (tracks) | 104 (33) | 93 (26) | 103 (32) | 110 (34) |
| repeat at 298K: median / 95% distance (ppm) | 0.0003 / 0.0011 | 0.0004 / 0.0012 | 0.0004 / 0.0013 | 0.0004 / 0.0013 |
| temperature coefficients (n, median ppb/K) | 141, -2.8 | 142, -2.5 | 139, -3.0 | 138, -2.5 |

The repeats show the samples unchanged over each series. WT, WT + mannose and L34K + mannose
agree residue by residue (median deviation from the four's median 0.07-0.17 ppb/K); apo L34K
does not (1.17). Its spectrum differs from the other three by up to 2.5 ppm in 1H (in the
reviewed lists too).

Apo L34K has minor peaks, which the owner identified as WT-like, stabilised at low temperature
(owner, Dec 2026). Searched for at each label's position in the other series, at the same
temperature (picked at 3 x noise, not held by a confident L34K link, within 0.03 ppm with 15N
x 0.15):

| reference | labels with a peak there, 278-298K | displaced positions (chance) |
|---|---|---|
| apo WT | 0.46 | 0.12 |
| WT + mannose | 0.30 | 0.12 |
| L34K + mannose | 0.65 | 0.10 |

Per residue (95 with a minor peak at two or more of 278-288K) the minor peak sits on apo WT in
the mannose pocket and on L34K + mannose elsewhere: 48, 50, 51, 53, 54, 133, 134, 138-140, 143,
144 within 0.002-0.022 of apo WT and 0.05-0.30 from both bound positions; 22-44 (34 itself 1.1
from WT), 58-79, 110-128 and 152-159 within 0.01 of L34K + mannose, where WT and WT + mannose
agree and the mutation shifts them. So the minor state is unliganded L34K in the WT fold, as
the owner expected (pocket like apo WT, the rest like mannose-bound L34K), and mannose binding
selects it. No confident L34K link lands on a minor peak: the tracker keeps to the major state.

Followed through the series (70 residues; minor/major height ratio, linewidths alike within
20%, so taken as the population ratio): 16% minor at 278K, 11% at 288K, 6.8% at 298K, 3.6% at
313K; one van 't Hoff fit with an intercept per residue (63 residues, 390 points) gives
dH = -33.7 +- 1.4 kJ/mol for major -> WT-like, dG = +6.5 kJ/mol at 298K, so -TdS = +40 kJ/mol:
the WT fold is enthalpically favoured and entropically costly in the mutant. Left out: 27, 60,
63, 64, 70, 77, 146 HE1, 152 (minor peak above 0.6 of the tracked one: the tracked peak is
weak at the cold end, or wrong for 64, whose L34K track is placed only at 298K).

The two states interconvert, slowly on the chemical-shift timescale:

- One equilibrium: a single dH fits all 63 residues (residual sd of ln ratio 0.34), so every
  residue reports the same population, as for one global conformational equilibrium.
- Reversible: the series ran upward (278K to 313K, about 2.7 h per spectrum) and then back to
  298K. The minor/major ratio at that repeat is 0.074 against 0.079 at the first 298K (median
  repeat/first 0.96, 35 residues), after 2.7 h at 313K where it was 0.037. So the WT-like
  population returns to equilibrium within one spectrum; loss of protein to aggregation or
  degradation would not come back.
- Slow: the peaks are separate, at their own state's positions (79 is resolved 41 Hz in 1H
  from its major peak, so kex << 2 pi x 41 = 260 s-1), and each minor peak moves with
  temperature as its own state does (coefficients against L34K + mannose or apo WT: r = 1.00,
  median difference 0.19 ppb/K; against the apo L34K major peak: r = 0.49, 1.24 ppb/K). Minor
  peaks are no broader than the same peaks in the reference series (1H -1.3 Hz, 15N +0.7 Hz
  median, IQR about +-3 Hz, from picked widths), so the lifetime broadening p_major x kex / pi
  is at most a few Hz: kex of the order of 10 s-1 or less. From the repeat, kex is faster than
  about 1e-3 s-1 (equilibrium within hours).
- A direct measurement would be 15N ZZ-exchange at 278-288K (11-16% WT-like; major-minor cross
  peaks if kex is about 0.5-50 s-1), or, if slower, real-time spectra after a temperature jump.

The earlier reading here (fast exchange with a WT-like conformation whose population rises on
heating) was wrong on both counts: the exchange is slow and the WT-like population falls on
heating. Fast exchange would also give the opposite sign. If an averaged peak sat at
p_major x major + p_minor x minor with p_minor falling from 16% to 3.6% over 35 K, then for a
pair of states, dTcoeff (second minus first) against the 1H shift difference (second minus
first) would rise by about +3.6 ppb/K per ppm. Compared pair by pair (single effects; no
averaging of apo and bound series), it falls instead: L34K major -> L34K minor -2.35 ppb/K per
ppm (r = -0.45, 50 residues), L34K -> L34K + mannose -1.71 (r = -0.37, 108). An earlier version
used L34K against the mean of the other three series (+1.7, r = +0.38) and L34K against WT
alone (r = 0.50), with the same conclusion. In slow exchange the population change alters
heights, not positions, so the different coefficients belong to the major L34K conformation,
not to the exchange: the gap between each major L34K peak and its partner narrows on heating
while the WT-like population falls. The slopes do not say which peak moves; against WT, the
WT and L34K peaks contribute about equally (L34K towards WT at 53 of 100 residues, WT towards
L34K at 57). Why is open; a further state in fast exchange with the major one, or simply a less
stable fold with weaker hydrogen bonds, are possibilities. Some L34K peaks also weaken at the
cold end more than in WT (height 278K/313K, L34K relative to WT: 159 0.14, 70 0.19, 60 0.28,
132 0.35, 34 0.39), which may be a faster process near the mutation and the pocket.

Residue fits that stand out (|coefficient| > 12 ppb/K or positive > 3): WT 166 (-12.3,
flagged), WT + mannose 3 (+20.1; weak peaks above 298K, now doubted there) and 38 (-14.5,
flagged), L34K 63 (-13.7, flagged), and 68 (+3.4 to +3.6) in WT and WT + mannose alike.

The construct is the lectin domain 1-160 followed by a 6-His tag (161-166). The peak labelled
166 (about 8.22 / 125.43 ppm, the strongest in the spectrum) is the C-terminal His on its own,
not the rest of the tag: its 15N is about 4 ppm above, and its 1H about 0.2 ppm below, the
random-coil value of an internal His, as expected next to the free carboxylate. The internal
tag His are unassigned. In the reviewed L34K hand list (`reviewed_pklists_01july2026/L34K.xpk`)
entries 30 (156) and 143 (166) have the same position and height, so the transfer gave both
confidence 0.5, putting 156 on the C-terminal peak and 166 on a weak neighbour (8.14 / 125.87).
In the other three series 156 is a separate peak at about 8.49-8.51 / 127.0. L34K 156 needs
confirmation from the 3D data. Neither label reached 0.9, so neither entered the confident
analyses. The tracker did its job here: it flagged the shared label instead of choosing.

### 600 MHz apo L34K (500 uM, Dec 2026)

The same temperatures on a more concentrated sample at 600 MHz (15N window 103-137 ppm, so some
peaks fold differently from 800 MHz). About 800 peaks picked per spectrum (280 at 800 MHz).

- **Estimated progress failed.** With the default `progress="shared"` the estimate came out
  0, 0.41, 0.89, 1.00, 1.00, 1.00, 1.00, 1.00 (278-313K), and the cold end followed a coherent
  wrong path (median 1H step +0.09 ppm against the true -0.016). Agreement with the
  assignment below fell to 1% at 278-283K, but only 2 wrong links had confidence >= 0.5: the
  doubt held. With `progress=` the temperatures, agreement is 75-89% away from 298K, with 7
  wrong links at >= 0.5 in the series. For temperature series, give the temperatures. Rerunning the four
  800 MHz series that way changes little:
  - 96-97.5% of links are on the same peak, and most changed links are on tracks already
    flagged (L34K 63, 64, 90, 166);
  - 9-12 changed links per series are confident in the new run;
  - median temperature coefficients move by up to 0.2 ppb/K, and only a few residues move by
    more than 0.5 ppb/K (WT + mannose 45 by 2.2, L34K 112 by 2.6);
  - the minor-state fit gives dH = -34.0 +- 1.4 kJ/mol (-33.7 before).
- **Assigned per temperature instead**, by `transfer_assignments` from the confident 800 MHz
  L34K links at the same temperature (800 positions folded into the 600 window): 110-144
  labels at >= 0.9 per temperature, median distance 0.005-0.008 ppm. The fitted offset runs
  from +0.010 (278K) to -0.008 ppm (313K), a probe-temperature or referencing difference of
  about 0.5 ppb/K between the spectrometers.
- **Minor state reproduced.** At the 800 MHz minor positions, the minor/major height ratios
  agree with 800 MHz:
  - 0.200, 0.172, 0.139, 0.101, 0.075, 0.056, 0.042, 0.026 at 278-313K;
  - 600/800 = 1.00-1.08 at 278-308K;
  - r = 0.90 over 315 residue-temperature points.

  Global van 't Hoff: dH = -36.6 +- 1.4 kJ/mol (47 residues), against -33.7 +- 1.4 at 800 MHz.
  The reference search finds the minor state at 78 residues (95 at 800 MHz; 68 in both). Free
  peaks sit at L34K + mannose positions in 55% of cases and at WT in 34%, against about 10% by
  chance.

The 800 MHz samples are 100 uM (titles), the 600 MHz one 500 uM (file names). Field and
concentration both differ, so a small difference could not be assigned to either. But
association (the minor state a dimer or larger, at a few percent) would raise the minor/major
ratio about five-fold from 100 to 500 uM; it agrees within 8% (about 2 K of probe calibration
at dH = -34 kJ/mol). So the WT-like state is a conformation of one molecule.
