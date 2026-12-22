# GUI design (phase 3)

Draft for review before implementation (Dec 2026). Decisions already taken are in `PLAN.md`
(phase 3, "Decisions"); this document proposes the design that follows from them. The owner's
answers of 14 Dec 2026 are worked in and marked "(owner)". Open items are under "Questions for
the owner". The rest is a proposal until the owner agrees. The owner said to start on 14 Dec
2026: the peak table rename is done and the prototype (step 1) is under way ("Order of work").

## What it is for

The first use is the tracker's review: you see a series overlaid, see the tracks, work
through the links the tracker doubts, fix them by clicking, re-run the tracker with the fixes
held, and write `.xpk` lists. The viewer under it must also serve the owner's usual way of
looking at data (owner):
- any number of separate Spectra windows, each with its own datasets (the same dataset can be
  in several windows) and its own view;
- 3D data as projections, chosen planes, or strips driven by a peak list.

CSP/CSD and the fits come later ("Later").

**Where it runs (owner):** locally on Windows, macOS and Linux, and sometimes over a remote
desktop.

## What already exists

- Spectra: `.nv` (with `.par`), NMRPipe, Sparky `.ucsf` (`io.read_spectrum`), 2D and 3D,
  read whole into memory (a 48 x 128 x 816 3D is 20 MB); noise (`picking.estimate_noise`);
  picking with t1-ridge flags (`picking.pick_peaks`); the value at a position
  (`picking.value_at`). Each axis has its spectrometer frequency, so differences can be given
  in Hz.
- Tracker (`tracking.track_series`): links with source, cluster, confidence (carried and per
  link), predictions, folds, ridge and NHD flags; tracks with shift, curvature, departure from
  the shared progress; fixed links (`fixed`: track, peaklist, peak) kept and given confidence 1;
  `TrackResult.peak_table` for `.xpk` output with placeholders marked.
- Static views: `plots.plot_track_overlay`, `plots.plot_track_region`, `plots.contour_levels`
  (5 x noise up by 1.2 to each peak's top), `plots.series_colors`.

Measured on the FimH temperature series (7 spectra, 256 x 900-940 points), Dec 2026, on the
Linux workstation:

| step | time |
|---|---|
| contour lines, all levels, one spectrum (contourpy) | 20-40 ms |
| contour lines, all 7 spectra | 0.15-0.3 s (about 0.6 million vertices) |
| matplotlib overlay of the 7 spectra, whole spectrum | about 0.8 s per redraw |
| picking all 7 (5 x noise) | 0.55 s |
| `track_series` with the 298K assigned list | 2.3 s (3.8 s with `starts=3`) |

So computing contours is cheap. The 0.8 s goes on drawing them, so the plotting toolkit
decides whether panning is live. Re-running the tracker after a fix takes a few seconds, so it
can run in the background.

## Principles

Carried over from hxex's window (its audits found these the expensive things to get wrong) and
from NMRawr's own rules:

1. **The library stays free of Qt.** The GUI calls the same functions a notebook calls.
   State the window keeps (the project, the decisions, the session) lives in modules without
   Qt imports, so it can be tested without a display.
2. **Decisions are data the library reads, not window state.** Every fix is a row in a
   decisions table that `track_series` takes, so a notebook or the command line reproduces the
   GUI's result from the same files.
3. **The session file holds only the view** (windows, zooms, contour settings, selections),
   never settings or decisions, as in hxex.
4. **Peaks are named by sample and peak number, tracks by label** (or, for unlabelled tracks,
   by their seed peak), never by row or by track number. Track numbers are output of one run
   and can change on the next.
5. **Never guess silently.** A fix the tracker cannot honour (a peak that is no longer there
   after re-picking, two fixes that conflict) is shown, not dropped.
6. **`.xpk` both ways**, so a list can go to NMRViewJ and come back.
7. **Each dataset is read once.** Windows show views of the loaded datasets, so the same
   dataset in three windows costs one copy. Its data are read when first needed and may be
   dropped to stay within a memory limit ("Hundreds of spectra").

## Workflow (tracker review)

1. **Open a series:** spectra in series order, with series values (temperature, pH,
   concentrations) typed or taken from `.par` properties, and optional lists per point (hand
   lists, assigned lists).
2. **Pick** (threshold, water band to leave out), or use lists already picked.
3. **Track:** choose the reference point and its seeds, the progress and the options ("Tracker
   options").
4. **Review:** go through the flagged links, lowest confidence first. For each: look,
   then confirm, re-link, mark "no peak", place a peak by hand, or swap with another track.
5. **Recalculate** (button) with the decisions held. Links the run changes are highlighted.
   Whether it should also run on its own after each fix is left until the owner has used it
   (owner).
6. **Write** one `.xpk` per spectrum and a track summary table. Optionally send a list to
   NMRViewJ, edit it there and read it back. Its labelled peaks become decisions, listed for
   checking.

## Windows

```
 Main window                                   Spectra windows (any number, separate)
+--------------------------------------------+  +-----------------------------+
| Datasets      | Flagged links              |  | FimH series, whole          |
|  283K.nv      |  0.12  74.HN   308K  path  |  |  overlay of 7, tracks       |
|  288K.nv      |  0.21  117.HN  308K  path  |  +-----------------------------+
|  ...          |  0.30  9.HN    293K  weak  |  +-----------------------------+
|  cbcanh.nv    |----------------------------|  | FimH zoom 8.0-8.5 / 118-123 |
|               | Track 74.HN                |  +-----------------------------+
|               |  points, shift and height  |  +-----------------------------+
|               |  against progress          |  | CBCANH strips from 298K.xpk |
+--------------------------------------------+  +-----------------------------+
 Crosshair fields in each Spectra window's status bar (black, red; typed in to move them)
  [8.2310][120.4500] [8.2470][120.7100]  ΔX (Hz) 12.80  ΔY (Hz) 21.10  Int. 1.2e6 8.4e5  red/black 0.70
```

- **Main window:**
  - the loaded datasets, with series order and values;
  - the flagged links (filters: point, reason, labelled or leftover tracks, reviewed or not);
  - the selected track's points (peak, source, confidence, position, height, decisions) with
    two small plots, shift against progress and height against progress (a wrong link usually
    shows as a kink);
  - all tracks as a sortable table (curvature, departure from progress, shift).

  Built so far (owner, 16 Dec 2026: the windows' actions were on a right click only, and the
  buttons under the peak lists did not read as theirs): Datasets, Peak lists and Spectra
  windows, each in a frame with its list and its buttons; a right click in a list gives the
  same actions. Spectra windows: Show, Rename... (F2), Save as session..., Close.
- **Spectra windows** (owner: any number, separate): each is a top-level window with its
  own datasets, contour settings per dataset, colours and zoom. A dataset can be in several
  windows with different views. A window can also hold a grid of panels (in the owner's
  screenshot of 14 Dec 2026: the whole spectrum and three zooms of a nine-temperature overlay
  in a 2 x 2 grid), each with its own datasets, zoom and levels, and the crosshair readout in
  the window's status line. Separate windows and panel grids can be mixed. Selecting a flagged link centres the windows that show its
  spectra on it (optional per window).
  - **Overlay to grid** (owner's idea, 15 Dec 2026; not scheduled): a mode that switches a
    window between its overlay and a grid of panels. The basic version splits the selected
    spectra into one panel each; a more advanced one lets the user choose which spectra
    are in each panel. To settle when it is built: whether the panels' axes are linked
    and their levels shared by default, and how the grid is laid out (rows and columns).
  - **Name** (owner, 15 Dec 2026; built): "Spectra" windows, even with one dataset; the
    title is "Spectra N: " and the window's dataset names. A window can be renamed (for
    organisation), in the "name" field of its view tab or from the main window's list
    (Rename..., F2, right click, or Window menu); the name replaces "Spectra N", and clearing it goes back.
    Sessions keep the name; "Spectrum N" in sessions saved before reads as "Spectra N".
  - **Icons** (owner, 15 Dec 2026; built in `gui/icons.py`), drawn in code so they need no
    files. A Spectra window's icon is a white tile with one contoured peak per spectrum,
    stepping along a diagonal, in the window's own positive contour colours (at most four:
    first, last and evenly between), redrawn when its spectra or colours change. The main
    window's (also the application's) is the "nmRAWR" wordmark on a dark tile (owner, 16 Dec
    2026, for the planned rename): one line, n and m white and RAWR amber. Since 16 Dec 2026
    (owner, replacing letters growing from n to the last R) every letter is the same height
    (n and m enlarged evenly to the R's), both R are bold italic, and A, W and the last R are
    pulled toward the letter before so the gaps look even. Below 48 pixels the whole word
    cannot be read and the icon shows "nmR" (not "nt", owner). It replaced "nmr tools" in two lines. The icon images, the README's wordmark
    (blue n and m on light backgrounds, white in GitHub's dark theme) and GitHub's social
    preview (`docs/images/`) are drawn by the same code (`icons.wordmark`, `paint_main`) with
    `docs/images/make_images.py`; run it after changing the icon. How much a
    desktop shows per window differs: GNOME groups one program's windows under one icon, and
    macOS shows only the application's icon. Changed 16 Dec 2026 (owner, after use on GNOME,
    where the shared dock icon flipped to whichever window set it last): every window keeps
    the program's icon; the coloured icons are shown only in the main window's list of
    Spectra windows.
- **Contour settings** per dataset per window, in a table with one row per dataset (as in the
  owner's screenshot): shown, selected, positive on and its colour and line weight, negative
  on and its colour and line weight, level (the lowest contour), number of contour lines,
  climb; a slider for the selected column, and buttons for automatic level, auto contours,
  same as current, levels - and levels + (named as on the toolbar). Lines is a number (1-60;
  no "to top"), and the climb steps by 0.01 and is never changed behind the user's back. Auto
  contours sets the climb (1.2, or the smallest that reaches the top in 60 lines) and the
  number of lines that reach the top, as ordinary settings; a new dataset starts with the
  automatic level and auto contours (owner, 14 Dec 2026). "Selected" (owner, 14 Dec 2026; all to start with) marks what the buttons,
  the controls for lines, climb and width under the table, and the window's level and plane
  actions (keys, scrolling, toolbar) change; the palette colours every dataset.
  Decided with the owner (14 Dec 2026): the level is in the spectrum's intensity units, not a
  multiple of the noise, so one value can be set for a titration series and intensity kept or
  lost seen directly at equivalent settings; "same as current" copies the level, climb and
  lines of the row last edited or clicked to the selected datasets. The automatic level is 5 × each dataset's own noise
  (and the starting level); it keeps the climb and lines. Each level shows its multiple of the
  noise on hover. Levels read in a power of ten shown in the column header (`level (×10⁵)`),
  chosen once per window so the automatic level reads 1-10; still raw units (owner, 14 Dec
  2026). Comparing intensities this way assumes the spectra are on one scale (same
  scans, receiver gain and processing). One dataset: positive black, negative red (owner, 14 Dec 2026).
  Overlays take a palette, chosen per window in the contour panel (`plots.PALETTES`):
  Temperature (blue cold to red hot, neighbours contrasting; spread along) and Titration (the
  owner's: black, red, green, blue, orange-yellow, cyan, then purple, magenta and more,
  in order); single colours can still be set per dataset.
  Rows can be moved (Up, Down) and a dataset taken out of the window (Remove; it stays open
  for other windows), with the buttons left of the table or a right click on a row, for the
  row highlighted (owner, 16 Dec 2026). Later rows are drawn over earlier ones. Each spectrum
  keeps its colours when moved (the palette menu colours them again in the new order); one
  left alone after a removal is black and red.
  Tick-box columns (Contours: shown, selected, +, -; Peaks tab: shown, alias) take Select all
  and Select none on a right click on their header or a cell (owner, 16 Dec 2026).

- **View limits** (owner, 16 Dec 2026): zooming out and panning stop at the spectral widths
  of the window's datasets (all of them together) and the peaks of the lists shown, where
  they are drawn; no space is shown beyond them. A list wider than the spectra (a reference
  for folds, a BMRB or predicted list) can be seen whole; with Alias its peaks fall inside.
  Full still shows the spectra.

### Axes across windows (owner)

Zoom and contour levels are independent per window. The axes of chosen windows can be linked,
so they zoom and pan together. Crosshair positions are shared through the nuclei
("Crosshairs").

**Ranges per nucleus** (owner, 14 Dec 2026; viewer step 2): the shown range of each axis can
be typed, per nucleus (for example 1H 6.0-10.5 ppm, 15N 100-135 ppm), as well as set by zoom
and pan. Ranges belong to one window (linked axes, above, are the way to share them).

**Views copied between windows** (owner, 16 Dec 2026; built): the View tab's "Copy view" keeps
the window's x and y ranges, "Paste view" shows them in another window, and "View from" (a menu
of the other windows with a nucleus in common) shows one window's ranges at once. Ranges go to
the axis of the same nucleus, whichever way round it is (1H on y in the target when it was on x
in the source); an axis whose nucleus the source lacks keeps its range (a 13C-HSQC takes only
1H from a 15N-HSQC). Only x and y: contour levels and the z range are not copied. Zooming
together (linked zoom) is not built; the "linked" boxes share the crosshair only.

Each Spectra window has one settings panel with tabs (owner, 14 Dec 2026): Contours first,
then view, plot, peaks and others as they are built. The tabs come with the view
tab (viewer step 2, built 14 Dec 2026); the toolbar button "Settings" shows and hides the
panel. The border between the spectrum and the panel is drawn as a grey bar, darker under the
mouse, so it can be seen to be dragged (owner, 16 Dec 2026).
- **plot:** settings for figure export: fonts and their sizes, padding, axis line widths and
  the like. They apply to the screen as well (owner, 16 Dec 2026). Defaults built before the
  tab (`model.PlotSettings`): an axis line and ticks on all four sides (numbers on the bottom
  and left only) and 12 pixels between the axis titles and the window's edge (owner).
- **analysis** is not a tab (owner, 15 Dec 2026): it is a flyout panel at the right of each
  Spectra window, one per window, working on that window's datasets and lists; it can be
  moved, floated as its own window and docked again. Its contents (how the window works with
  titration and other series data) are to be settled; the peak inspector and the series
  table are candidates. Owner, 16 Dec 2026: the series belongs to the Spectra window (the
  window groups the datasets analysed together), and the flyout is where its table goes, with
  tall panes for tables of datasets and the analysis that follows: a Series tab, then the peak
  table and related ones. A series can have hundreds of spectra (the Oct 2026 HDX sets hold
  600-800), so a window must be able to show only a subset of them. Built the same day: the
  flyout (Analysis, a toggle at the right end of the toolbar, hidden to start; the whole
  height of the window) with the Series tab ("Series: the part track review needs first").
  Owner, 22 Dec 2026: closing the flyout made the spectrum take the whole window, and the
  spectrum changed size on each open and close. Now opening it widens the window by the
  flyout's width and closing it (the toolbar toggle or its own close button) narrows it again,
  so the spectrum keeps its size (`SpectraWindow.set_panel_shown`). The settings panel does
  the same with the window's height (owner, same day: the spectrum's aspect ratio matters,
  above all for figures). At the screen's right or bottom edge the window moves left or up to
  make room, and back when the panel closes; a maximised window cannot grow, so there the
  spectrum gives way. A panel opens at the size it had when closed; a panel moved to another
  side follows the side it is on; floated, it does not change the window.
- **The main window's dataset list** (owner, 16 Dec 2026): its fixed height makes it hard to
  see what is open. Resizing and popping it out are wanted; groups maybe later. Once sample
  and conditions are linked to datasets, an expanded dataset table, sortable by any of them,
  belongs here. Built the same day: Datasets, Peak lists and Spectra windows are panels
  stacked in the main window (the log below them), resized by dragging the borders between
  them, and each floated as a window of its own (as tall as wanted) and docked again; they
  cannot be closed. The Series frame first built there went to the analysis flyout.

The owner's example (a screenshot of the view settings they use now, 14 Dec 2026) is the
model for the **view tab**:
- one row per axis: x, y and, for 3D data, z (the planes): minimum and maximum in ppm, the
  nucleus, and which of the data's dimensions is on that axis;
- for each axis, a menu of quick ranges: full, first half, last half, and for z first plane,
  last plane, centre plane;
- z as a range: one plane is the plane view, several planes are a stack ("3D views");
- a small overview of the whole spectrum with the shown part marked (draggable), and a
  position bar for z.

### 3D views (owner)

A Spectra window shows a 2D view of each of its datasets. For a 3D dataset the view is one
of:
- **a plane:** the dimension across the plane is chosen, and the plane is stepped through
  (keys or slider, position shown in ppm). Contours are computed per plane on demand and kept.
- **a projection:** maximum (or sum) along a chosen dimension, computed once.
- **a stack** (owner, 14 Dec 2026; viewer step 2): the planes of a chosen range along one
  dimension drawn on top of each other in the same 2D view, with no offsets (seen from the
  chosen side: any two dimensions as x and y, the third as the stacked one, each with its
  range). Not a 3D view and not a projection: every plane's contours are drawn. All planes in
  the range are drawn; if that would make redrawing too slow, the window says so rather than
  dropping planes silently (drawing stops at 5 million vertices and says so). Every redraw
  costs as many vertices as its planes together (the nAD + ABD1 CBCANH at its automatic level: 170,000 vertices for
  all 48 15N planes, 184,000 for all 128 13C planes, contours computed in 0.7 s; the FimH
  overlay's 590,000 draw in about 20 ms).
- **strips from a peak list:** for each peak of a list (for example an HSQC list), the plane
  at the peak's shift in one dimension, cut to a narrow window around its shift in another
  (for an HNCACB: the 13C-1H plane at the peak's 15N, around its 1H). The strips are placed
  side by side, in list order or sequence order, labelled, and scrolled. A horizontal crosshair
  runs across all strips, for matching CA and CB between residues. Expected shifts can be drawn
  as lines in each strip (CA solid, CB dashed, residue i-1 dotted), from an assigned list or a
  BMRB entry, as in the BARD1 figure
  (`nmrdata/BARD1/claude_analysis/labels_151-154/plot_151_154.py`: HNCACB strips at candidate
  positions with the apo shifts from BMRB 51523). Strips are a viewer feature for 3D assignment
  data and do not depend on the tracker. The later assisted-assignment work builds on them
  (PLAN.md, "Later, not scheduled").

Datasets whose dimensions match can overlay in one window (an HSQC over a 3D's 1H-15N
projection).

### Mouse and keys (owner)

Names in the window (key layouts, modes, menus) do not refer to other programs (owner).

- **Two modes:** cursor mode, where clicks place crosshairs, and selection
  mode, where left click acts on peaks (select, re-link a track to a peak, open a peak's
  menu). A key and a toolbar button switch between them.
- **Keys in a Spectra window:**

  | key | action |
  |---|---|
  | `+` / `-` | zoom in / out |
  | `f` | full spectrum |
  | `e` | expand to the box between the red and black crosshairs |
  | arrow keys | pan the zoomed spectrum |
  | Ctrl + up / down | contour levels up (towards the peak tops) or down (into the noise), one level step at a time |
  | up / down, in a 3D plane view | step through planes (owner) |
  | Shift + up / down, in a 3D plane view | pan up and down (where the plain keys step planes) |
  | Page Up / Page Down | step through planes, as well (Shift: 10 planes; Fn + up / down on a Mac laptop) |
  | numeric keypad 8, 2, 4, 6 | pan, where there is a keypad |
  | `,` / `.` | the previous / next dataset alone (the series' points); `<` / `>`: 10 at a time |

  Decided with the owner (14 Dec 2026):
  - **Key map in the settings.** Every key can be changed, and two layouts come with it:
    "Set 1" (above: up / down step planes in a 3D plane view) and "Set 2" (arrow keys always
    pan; Page Up / Page Down step planes). Set 1 is the default; the owner's muscle memory is
    the reason, and the owner is the main user.
  - **Buttons** on each Spectra window's toolbar do the same: zoom in and out, full, expand to
    the crosshair box, previous and next plane, contour levels up and down.
  - **Mouse and trackpad:** scrolling moves the lowest contour level into or out of the noise
    (away from you: up, out of the noise), one level step per wheel notch; Shift + scroll (two
    fingers on a trackpad) pans; Ctrl + scroll zooms about the mouse; Alt (Option) + scroll
    steps planes. Changed by the owner on 14 Dec 2026, after trying the prototype; it was
    scroll to pan and Shift + scroll for planes. On macOS, Shift + a mouse wheel scrolls
    sideways, so it pans left and right there; on a trackpad it pans both ways.
  - On macOS, Qt puts the Command key where these say Ctrl, so Ctrl + up / down becomes
    Command + up / down there. That avoids macOS's own Control + up / down (Mission Control,
    App Exposé).

### Crosshairs (owner)

- **Black crosshair: left click. Red crosshair: middle click.** Click and hold drags the
  crosshair, starting from the mouse position (cursor mode).
- Where there is no middle button (macOS trackpads, some mice), Option/Alt + left click
  places the red crosshair (owner).
- **Crosshair fields** in the status bar of each Spectra window (owner's layout, 16 Dec 2026):
  - black x, y and red x, y in boxes, the text in the crosshair's colour, 4 decimals in ppm;
    a shift typed in (Enter, or leaving the box) moves the crosshair there, in every window
    when the axis is linked, and the view follows (keeping the zoom) when it is outside; Esc
    puts back the shown value;
  - ΔX and ΔY (Hz), red minus black, with the spectrometer frequency of the first dataset
    shown (it differs between 600 and 800 MHz datasets); the difference in ppm is in the
    tooltip;
  - Int.: the intensity at each crosshair in the first dataset shown, in the crosshair's
    colour, and red/black;
  - in a narrow window red/black goes first, then the intensities.
- The two crosshairs together can set the zoom of this or another window.
- **Shared by nucleus across windows (owner):** a crosshair placed in one window moves in
  every window that has that nucleus, in the dimensions it has (a 1H-15N position moves the
  1H line in a strip window and selects the 15N plane where planes follow the crosshair).
- **Two axes of one nucleus** (a COSY, an HCCH-TOCSY or 13C-NOESY plane with two 1H axes;
  owner, 14 Dec 2026): one of them is linked to the other windows and the other keeps the
  window's own position, chosen with a "linked" box per axis in the view tab (x by default).
  This replaces swapping the two 1H dimensions to choose which one follows a reference
  13C-HSQC: tick the one that should follow. An axis unlinked keeps where its crosshair was;
  one linked moves to the shared position.

### Tracks on the overlay

As in `plot_track_overlay`: a line through each track's points, a dot per point in that
point's colour, open where the confidence is below 0.5, the label at the first point;
placeholders as hollow squares, clusters marked. Shown for all tracks in view, the selected
track only, or the flagged ones. Hand lists can be shown alongside (crosses on a dashed line).
Picked peaks as small marks (toggle), ridge-flagged ones dimmed.

### Drawing

Contour lines are computed once per dataset, view and level setting (contourpy, which matplotlib
already depends on) and kept. Each dataset is drawn as one path per sign, so a window with 8
spectra has about 16 drawn items however many levels they have. Panning and zooming then only
move the view. Changing a dataset's levels recomputes that dataset only (20-40 ms on FimH), fast
enough to follow a slider. Lines are kept per level, so moving the levels one step (by the
ratio between them) computes one new level per dataset. Redraw times measured with the
prototype are under "Order of work", step 1.

**Level steps** (owner, 16 Dec 2026: the mouse wheel on levels is where drawing got into the
most trouble):
- Each dataset and sign is one item holding a path per plane and level, so a step builds the
  path of the level that changed only; paths of levels just left are kept for stepping back.
  On the FimH overlay (8 spectra) a step up went from 150-240 ms to 40-63 ms (about the
  repaint) and a step down from 165-416 ms to 94-216 ms. contourpy does not release Python's
  lock, so computing the datasets in threads does not help (measured: slower).
- A step (wheel, keys, the contour panel) changes the level at once and is drawn once the
  input waiting has been read: while drawing keeps up every step is drawn (a 2D overlay at
  usual levels, to watch peaks change); steps that come while a redraw runs are drawn
  together, at the last level. No threshold: it follows the machine.
- Contour work that would take longer than 150 ms (by the recent time per plane) goes to the
  background from the start, with "drawing N of M planes" and Stop (Esc) in the status bar.
- The wheel stops before the limit: a step down whose contours would pass 5 million points
  (estimated from the points per level drawn now, with a 10% margin) is not taken, and the
  status bar says why. When a level change meets the limit anyway (several fast steps from a
  part-drawn stack), the levels go back to the last complete drawing, which is cached; after a
  fast spin with no step drawn complete that is where the spin started. A typed level is not
  held back (drawing stops at the limit).
- Measured on the nAD + ABD1 CBCANH, all 48 15N planes, ten notches 30 ms apart from
  4 x noise: the longest wait for input 0.17-0.36 s (it was 0.5-0.8 s), and the stack is
  never left part drawn.

The status bar shows the times measured on the machine in use (not estimates): "draw 12 ms",
the last repaint of the whole plot (every dataset and plane shown, peaks and crosshairs), and,
after contour work, "contours 35 ms/plane", the average time to compute one plane of one
dataset in that work. The contour time stays until a view change that computes nothing (a
cached plane, a pan). Every repaint and computation is also in the log.

## Sessions

Built 15 Dec 2026 (owner: before the peak lists, so a set of windows need not be built again
each time the viewer starts). File menu: Open session, Save session (Ctrl+S; to the session
last opened or saved) and Save session as; a session file given on the command line opens as
a session. Module `nmrawr.gui.session` (no Qt).

- **What it keeps:** the datasets by file (each opened once, however many windows show it;
  read when first drawn), and per Spectra window its title, place and size on the screen, axes (nuclei, z
  range, linked boxes), shown ranges, the window's power of ten for levels, palette, cursor or
  selection mode, the crosshair positions of unlinked axes, whether the settings panel is open
  and which tab, and per dataset its dimension choices and contour settings (shown, selected,
  signs, colours, width, level, lines, climb), as saved, not made afresh. The shared
  crosshair positions too. Not the key layout (a setting of the viewer, not of a session),
  and no data.
- **Format:** JSON, with a format name and a version. Planned as TOML; Python reads TOML but
  cannot write it without another package, and JSON needs none. Reading is tolerant: keys a
  version does not know are logged and skipped, missing ones take their defaults, and a
  session from a newer version opens with what this one knows (and says so).
- **Paths:** relative to the session file when the dataset lies in its folder or below (a
  folder copied to another machine opens), else absolute, always with `/`; the absolute path
  is written as well, so a session file moved on its own still finds its data.
- **Files not found:** the viewer asks for each one (Cancel leaves it out). One found also
  finds the others moved the same way (the folders that differ between its old and new path
  replaced in theirs). Datasets left out are named in the status bar and the log; their
  windows open with the rest.
- **Unsaved work** (owner, 16 Dec 2026): quitting or opening another session asks once, with
  a box per item, all selected to start: the session, and on quitting each peak list with
  unsaved edits; the session and the lists are separate choices (owner). "Save selected and
  quit" (opening: "... and open") saves the lists selected (to their `.xpk` file, the old one
  kept as `.bak`; a list without one asks where) and then the session; "Quit without saving"
  ("Open without saving"); Cancel. Items not selected are lost.
  - The session counts as unsaved when its windows were never saved, or changed since the
    session was opened or saved: datasets, peak lists and their display, contour settings,
    palettes, window names, axes. Looking around is not a change: zoom and pan, the
    crosshairs, the planes shown, window places, the mode and the settings panel. Nothing
    unsaved: no question (opening a session used to ask every time).
  - A session cannot refer to a list never saved to a file, so saving the session with such a
    list not selected fails and says so (save the list, or close it).
  Datasets made in memory (not read from a file) cannot go in a session, and saving says so.
- **Add session** (File menu; owner, 16 Dec 2026): a session's windows open beside those
  open. Datasets and peak lists open already are used as they are (one copy each, unsaved
  edits included); the crosshairs stay where they are; a window number in use takes the next,
  a name in use gets " (2)". The session open stays the one saved to, now with unsaved
  changes. With no windows open it is Open session.
- **Save window as session** (Window menu, or the main window's Spectra windows section): one
  window saved on its own, as a session of that window (its datasets, peak lists, contours,
  view). Opened, it is a session of its own; added, it joins the windows open. The session
  open is not changed.
- **Open recent** (File menu; owner, 16 Dec 2026): the last 10 sessions opened or saved,
  newest first, kept between runs in the program's settings (`QSettings`, "NMRawr"); a file
  no longer there is shown greyed, "(not found)"; "Clear list" empties it. Sessions only, not
  spectra or peak lists.
- A window off every screen (a session from another display) is put on the main screen at
  its saved size.

Measured on the FimH overlay (3 temperatures) and the nAD + ABD2 CBCANH in a second window
with a 4 ppm 15N stack: restored in 1.9 s (reading the files and their noise), with the same
contour vertices, planes and ranges as saved.

Later: panel grids and linked axes between windows. Peak lists and their display settings are
kept since the peak lists were built; asking before closing a changed session, since 16 Dec
2026.

## Peak lists

Proposal (14 Dec 2026). Peak lists are part of the viewer and need nothing from the tracker.
Order (owner, 15 Dec 2026): showing and managing existing lists, then picking and editing,
then analysis (the flyout). Lists of three dimensions are shown from the start (owner), which
needs library item 11 first.

**Reading.** Any list NMRawr reads: `.xpk`, Sparky, NMR-STAR and NEF peak lists, and BMRB
or STAR assigned shifts turned into expected peaks (`io.read_peaklist`, `io.read_bmrb`,
`io.hsqc_from_shifts`). A list is attached to a dataset (shown wherever that dataset is shown)
or shown on its own over any dataset with the same nuclei. The `.xpk` dataset field is not used
to pair a list with a spectrum (PLAN.md, titration check): the user chooses, and the window
can suggest the dataset whose picked maxima the list fits best.

**Showing.** Peaks as marks with labels (label, number, or none), per list: colour, mark
(owner, 15 Dec 2026: a choice per list between a cross of fixed size on screen and a box: the
peak's bounds from the list (`.xpk` `.B`; owner, 16 Dec 2026, after half-height boxes hid
inside the contours; about 1.5 times the half-height width in the lists under `nmrdata`), else
its linewidths, a square of the mark size where it has neither, as tracker output has none;
with lines through the centre across the box, owner, 16 Dec 2026, so the centre is seen),
mark size,
labels on or off. Peaks of lists whose fold is unknown are drawn where they are seen.
- **Alias** (owner, 16 Dec 2026; per list in the Peaks tab, off by default): peaks outside
  the spectrum's window are drawn where they alias into it (circular wrap by the spectral
  width, as quadrature-detected spectra fold; `Axis.fold`), with dashed marks and their folds
  after the label (written shift = drawn + fold x spectral width: Arg NE at 85 ppm in a
  99-137 ppm window, "(-1)"). The window is that of the first dataset shown (x, y)
  and of the 3D the window steps by (z). Off, peaks are drawn at the shifts the list writes.
  Selecting, moving and re-centring work where the peaks are drawn; the list keeps its
  shifts (a move changes them by as much, a re-centred folded peak keeps its fold). Mirror
  folding (old real-only or TPPI data) is left out.

**Built (step A, 15 Dec 2026):** showing and managing lists that exist.
- **Main window:** a "Peak lists" pane (File > Open peak lists, or Open... under the pane):
  each list's name, dimensions with their nuclei, number of peaks and file; Add to window (no
  question when one window is open), Table, Close (takes the list out of every window and
  closes its table). Each file is read once; names are kept unique, since peaks are named by
  list and peak number.
- **Peaks tab** of each Spectra window (after Contours and View): one row per list shown, with
  shown, the count of peaks drawn, colour by, its groups (a box to show or hide each, as + and -
  for contours, with its count in view and its colour), mark (cross or box), size (the cross's
  arm in pixels; the labels follow), labels, the list's dimensions on x, y and z (dropdowns as
  for datasets: any dimension may be chosen, one whose nucleus differs from the window axis is
  marked, picking one already used swaps them; z may be none) and planes ± ("3D", below); Add
  list (lists open, or a file), Remove, Table.
- **Colour by** (owner, 15 Dec 2026; one setting for every list, 2D or 3D, in place of an
  off-plane colour for 3D lists only): planes (on-plane, off-plane; the default, one colour for
  a list without z), one colour, assigned (a label in any dimension, or none), labelled
  dimensions (a label in every dimension, some, none: what is filled in, not what it means, so
  the owner's H+N / N-only / bare-number habit shows without NMRawr reading it), sign
  (positive, negative, no height). The first group takes the list's colour, the others defaults
  unlike it (grey for unassigned, none labelled and no height; orange for some labelled;
  vermilion for negative; off-plane a paler tint), each changeable. Later groupings: picked by
  hand or by the picker, possible t1 ridge (with picking); tracker confidence and source; shift
  change or height as a colour scale (analysis).
- **Label size** per list in points (owner, 16 Dec 2026: per list now, apart from the mark
  size; a default for new lists in the general settings when they are built; figure fonts in
  the plot tab).
- **Labels:** the list's label (the 1H dimension's, else the first dimension labelled, so a
  label in the 15N column only shows), the label of the dimension on x or on y (in a 13C plane
  of an HNCACB, CA and CB: added 15 Dec 2026 after seeing only "52.hn" on both peaks of a
  residue), the peak number, or none; a peak without a label shows its number as `#37` (owner,
  15 Dec 2026), so it is not read as residue 37. Labels are not drawn when over 2000 peaks are
  in view (the tab says so); marks always are.
- **Colours:** in an overlay a list takes the colour of the dataset with its name (a list per
  spectrum of a series); otherwise the next of a colour-blind-safe set (blue, vermilion, green,
  purple, orange, sky blue), so a list on one black spectrum is not black.
- **3D:** a list follows the window's axes by its nuclei. A list with a dimension on z shows
  its peaks on the planes shown (z within half a plane spacing of them) and, per list ("planes
  ±" in the Peaks tab, 2 by default; 0 for on-plane only), off-plane peaks up to that many
  planes beyond (owner, 15 Dec 2026: the usual convention). Coloured by planes, off-plane peaks
  are a group of their own; coloured by anything else, they are drawn in a paler tint of their
  group's colour (owner, 15 Dec 2026), so on the HNCACB coloured by sign, CA and CB show in two
  colours and off-plane peaks of each in a paler one. Planes are counted in the
  spacing of the 3D the window steps by, from the planes actually shown. A stack shows its
  planes' peaks as on-plane. A list without a z dimension (an HSQC list over a 3D) shows on
  every plane, as does a 3D list over a 2D (its 1H and 15N, say). The count beside each list
  says how many are drawn ("8 of 195"), and each group its count.
  (Built first with each peak reaching half its own z linewidth, after the nAD + ABD2 HNCACB
  left strong contours of neighbouring residues unmarked with half a plane; replaced the same
  day by the planes setting, which is what the owner is used to.)
- **Peak table window** (one per list): number, then label, shift and width per dimension,
  intensity, volume, comment; sorted by value (labels by their residue numbers: 2.HN before
  10.HN, W103 by 103, unlabelled last; owner, 16 Dec 2026), filtered by any text; up and down
  arrows go to the previous or next peak in the table's order (selected and centred); selecting rows selects
  those peaks in every window (drawn heavier, with a ring) and selections elsewhere select the
  rows; double-click centres each window showing the list on the peak, keeping the zoom, and
  moves its planes there (keeping a stack's width).
- **Sessions** keep the lists by file and, per window, each list's display settings and
  dimension choice; list files moved are found with the datasets.
- Library: `nmrawr.peaklists.PeakList`, `io.read_peaklists_nd` (library item 11); Qt-free
  window part `nmrawr.gui.peakview`.

Seen while checking on the nAD + ABD2 data: `600/cbcanh_nAD_ABD2.xpk` sits 1.0 ppm (15N) and
-0.06 ppm (1H) off the CBCANH in `600/2_CBCANH_NUS/1/scripts/`, the spectrum its header names
(with the offset, 98 % of peak signs agree with the spectrum, against 64 % without): that
spectrum was processed or referenced again after the list was picked. The viewer draws lists
where their shifts are; it does not move them.

Not yet (step A): attaching a list to a dataset, labels drawn with a halo for reading over
contours, NMR-STAR and NEF lists with more than two dimensions.

**Built (step B, 16 Dec 2026):** picking and editing (`nmrawr.gui.peak_edit`).
- **The list edited:** one per window, ticked in the Peaks tab's "edit" column (kept in
  sessions); picked and added peaks go there. With none ticked, a list "<dataset> picked" is
  made, with the dataset's dimensions (direct first), and ticked (owner, 15 Dec 2026). The
  dataset picked in, and whose heights are read, is the only one shown, else the one named
  as the list, else the only one ticked "selected" in the Contours tab.
- **Two ways to pick** (owner, 15 Dec 2026):
  - one peak (P at the mouse, else at the black crosshair; Pick one): the nearest maximum
    within 6 points, above 4 x noise, of the sign of the spectrum there, with its position,
    height and widths (`picking.peak_at`). It is added even where the list has a peak: the
    owner picks a well-shaped peak, often one already assigned, and drags the new peak onto
    one too weak or overlapped to pick, so it carries a good shape there. At 2 x noise a
    maximum of the noise was found almost anywhere, hence 4 x;
  - a region (Pick view, Pick box: the box between the crosshairs): every maximum above the
    threshold (10 x noise by default), positive, negative or both, with a 1H range left out
    (the water line, typed as "4.6-4.9"). A maximum within a linewidth of a peak of the list is
    skipped and counted ("2 skipped"), so picking again does not double the list. On FimH 283K:
    220 peaks in 0.08 s, 152 of the 154 of the hand list among them.
  - Picking is in 2D 1H-X spectra; 3D picking comes later (owner), and a list with a third
    dimension takes no picks yet (it says so).
- **Adding** (A): a peak at the black crosshair, with the spectrum's height there and no
  widths; in a 3D list, at the middle of the planes shown.
- **Selecting** (selection mode, M): a click selects the nearest peak within 8 pixels (Ctrl:
  adds or removes it), a drag selects the peaks in a box (Ctrl: adds them), a click on nothing
  clears. The middle button still places the red crosshair.
- **Moving:** Shift + drag moves the selected peaks (owner: only with a key held, so none is
  moved by accident), drawn moving while dragged. A moved peak keeps its widths (the shape it
  was picked with) and takes the spectrum's height at its new place (owner, 15 Dec 2026).
- **Re-centring** (R): the selected peaks to the nearest maximum within 4 points above 5 x
  noise (`picking.recentre`), never two onto one: the peak nearest the maximum moves, the
  others stay and the log says why, as does a peak with no maximum near (a placeholder is not
  moved onto the noise). On the FimH 283K hand list: 140 of 154 moved (median 0.001 ppm), 11
  left on a maximum another peak took, 3 with none near. 2D lists only for now.
- **Fixing** (L, or Fix in the Peaks tab): the selected peaks are fixed, and re-centring leaves
  them (a lock beside the mark; "Fixed peaks" below); with all of them fixed, L frees them.
- **Deleting** (Del, Backspace), and **labels and comments** edited in the peak table
  (double click or F2 on the cell).
- **Undo** (Ctrl+Z, in a Spectra window or a table, or the Undo button): every change, the
  latest first, whichever list it changed (200 kept).
- **Saving** (Save... in the Peaks tab or under the main window's list): NEF or `.xpk` (see
  "Writing"), by default a new file beside the one read (`<name>_edited.xpk` or `.nef`);
  choosing an existing file asks, and a copy of it is kept (`<name>.xpk.bak`, numbered when one
  exists). The list refers to the file
  saved from then on. Lists changed since read or saved are marked * (main window, Peaks tab,
  table title); closing one or quitting with changes asks first, and saving a session says
  which lists have changes it does not hold.
- **Files changed by another program** (owner, 16 Dec 2026; for a second NMRawr, NMRViewJ
  or a script writing the same list): each list's file is remembered as read or saved here
  (time, size and a digest of the contents; `gui/listfiles.py`), and watched.
  - Saving over a file whose contents changed since asks: "Save as...", "Overwrite" (the other
    version kept as `.bak`), Cancel. A file only touched or written again unchanged does not
    count.
  - A change seen on disk asks, as a text editor does: "Reload" or "Keep this version". With
    unsaved changes here it says they would be lost, and Keep is the default; Undo after a
    reload brings back the peaks as they were. Kept, the file shows "(changed on disk)" in
    the main window's list and is not asked about again until it changes again; saving over
    it still asks. A file deleted or moved shows "(not on disk)" and a message.
  - Reload (button under the main window's list): reads the files of the lists selected
    again, asking first about unsaved changes.
  - Programs that save by writing another file and renaming it over the list are followed.
- Library: `PeakList.add`, `delete`, `update` (numbers kept; a new peak takes the next after
  the highest), `to_table` (equal to the reader's table for every list under `nmrdata` tried),
  `io.write_xpk_peaklist` (item 10).

Not yet (step B): 3D picking and re-centring; NMR-STAR writing of edited lists.

**Editing** (selection mode; each change can be undone):
- pick in the zoomed region or the crosshair box (threshold in x noise), into a list;
- add a peak at a crosshair; delete; move by dragging or re-centre on the nearest maximum;
- edit label and comment (in the window or the peak table);
- peaks marked as fixed are never moved by re-centring (the "re-centring a hand list" to-do
  item in PLAN.md).

**Writing.** NEF, `.xpk` and Sparky from the viewer (below); NMR-STAR later (PLAN.md). An edited list is saved under a new name by default;
overwriting the original asks first and keeps a copy.
For `.xpk`, an edited list keeps the fields of unchanged peaks as read (couplings, bounds, user
fields, flags). `io.write_xpk` writes those with defaults now (library item 10).

**NEF as NMRawr's own list format** (owner, 16 Dec 2026; built the same day, `io.nef`). NMRawr may replace NMRViewJ for most work, so lists need a format that holds what
NMRawr adds to them; `.xpk` stays compatible with NMRViewJ without having to carry it.
- **NEF with NMRawr's own columns.** A list is written as a NEF `nef_nmr_spectrum` saveframe:
  the standard tags (dimensions with frequency, spectral width and folding; per peak the
  height, volume, positions, and the assignment as chain, sequence code, residue name and
  atom), and tags prefixed `nmrawr_` for the rest, which other programs skip:
  - per dimension of a peak: `nmrawr_label_<i>` (the label as written, which NMRawr reads
    back in preference to the split assignment), `nmrawr_width_<i>`, `nmrawr_bounds_<i>`;
  - per peak: `nmrawr_comment`, `nmrawr_status` (the `.xpk` `stat` of a list read from one),
    `nmrawr_fixed`, and later the tracker's fields;
  - per list: `nmrawr_dataset` (the spectrum it was picked in or belongs to; "Not yet
    (step A)" above).
- **Assignments** are split where the label is a residue and atom (`11.H`, `A11.HN`, with the
  nomenclature rules NMRawr already reads labels by); a label that is not (`?`, `sc1`,
  free text) leaves the standard fields empty (`.`) and is kept in `nmrawr_label_<i>`. Chain
  code empty (`.`) unless the label names one (owner, 16 Dec 2026: it matters for PyMOL
  selections later); residue name from the label's letter, else empty.
- **Reading:** NEF peak lists are read whole (every dimension, `PeakList`), with the
  `nmrawr_` tags where present; a NEF from another program reads from its standard tags
  (labels from the assignment). A file's shift lists come as lists of expected peaks, as
  before. A file with one peak list names it after the file (as `.xpk`), one with several
  `<file>_<saveframe>`.
- **One list per file** when NMRawr writes a new one (files are tracked and reloaded per
  list). A list read from a NEF file holding several is saved back into that file: its
  saveframe replaced, every other saveframe (other lists, shifts, sequence, restraints) kept as
  read, as for the `.xpk` round trip.
- **Which format Save writes:** the list's own (an `.xpk` list stays `.xpk`, compatible) while
  it holds nothing `.xpk` cannot; when it does, Save asks first (owner, 16 Dec 2026): "Save as
  NEF..." (the list follows the new file), "Save .xpk without them" (naming what is left out:
  "3 fixed peaks"), Cancel. New lists (picked here) are NEF. Save as... offers the list's
  format first while nothing would be left out, else NEF; then the others.
- **Sparky** (owner, 16 Dec 2026: Sparky does not read NEF, so it stays, but never loses
  information silently): `io.write_sparky_peaklist` writes every dimension in Sparky's order
  (the direct one last; a list read from Sparky as read), the assignment in Sparky's form
  (`11.HN` as `11N-H`; a label that is not a residue and an atom as `?`) and the height.
  Saving as Sparky asks first, as for `.xpk`, listing what it leaves out
  (`io.sparky_not_kept`): fixed peaks, comments, labels written as `?`, linewidths and box
  sizes, volumes, and peak numbers (Sparky numbers peaks by line). Sparky and POKY read NEF
  only through a conversion (POKY's format menu, or NEF-Pipelines).
- **Not written:** a molecular system (NMRawr does not know a list's sequence); programs
  that require one may refuse a list-only NEF file.
- **Library:** `io.write_nef_peaklist`, `io.read_nef_peaklists` (pynmrstar, already used for
  reading: no new dependency); `io.read_peaklists_nd` reads NEF lists whole. Every readable
  `.xpk` among the first 150 under `nmrdata` comes back from NEF field for field. NMR-STAR v3 writing for deposition
  stays with the sample records (library item 15).

**Fixed peaks** (built 16 Dec 2026, on the NEF format): a per-peak `fixed` flag in `PeakList`
(default false), set on the selected peaks with L or the Peaks tab's Fix (freed when all are
fixed already), a tick box in the peak table, and drawn with a small lock below left of the mark (owner, 16 Dec 2026: a lock or an anchor is the
usual sign; drawn as a shape, not a font character, so it looks the same on every system).
Re-centring (`picking.recentre`) leaves fixed peaks in place and says so; moving by hand and
deleting still work on them. Saved in NEF (`nmrawr_fixed`); not in `.xpk` or Sparky (Save
asks, above). The library takes the flag, not the owner's label conventions (PLAN.md, "To do",
re-centring a hand list).

## Peak tables and the peak inspector

Proposal (14 Dec 2026).

**Peak table window**, one per list (any number open; its own window, owner, 15 Dec 2026):
- the columns of the peak table (`peaks.py`): number, label, shifts, widths, intensity, volume,
  comment, flags (fold, ridge, placeholder, fixed), and for tracker output the track, source
  and confidence;
- sortable, filterable (text, label range, flags), and label and comment editable in place;
- selection is shared with the Spectra windows: selecting rows marks those peaks, and
  double-clicking one centres the windows showing that list on it; selecting a peak in a
  Spectra window (selection mode) selects its row;
- copy rows to the clipboard (tab separated, for a spreadsheet), and save the table as CSV.

**Series table:** for a series or several lists, one row per label and a column per list
(shift in 1H, shift in the heteronucleus, intensity, or combined shift change from a chosen
list). It is the tracker's links as a table, and it works for hand lists too.

**Peak inspector** (one panel, follows the selected peak):
- the peak's fields, which list and dataset it belongs to, and its signal-to-noise;
- slices through the peak in each dimension (the 1H row and the heteronucleus column), for
  every spectrum shown in the window (series colours), with the Gaussian the picker fits, so
  heights, widths and shoulders can be judged and compared through a series;
- neighbours within a few line widths, and how much they contribute at the peak's position
  (crosstalk, as in the HDX notes in PLAN.md);
- for a peak on a track: its track, source, confidence, the reason for doubt and the other
  candidates (library items 5 and 6);
- for a 3D peak: a strip at its position.

## Samples and conditions

Asked for by the owner (14 Dec 2026): shifts from different lists associated with a sample
under its conditions, building towards a BMRB deposition helper (NMR-STAR writer). The design
below is a proposal. Most of it is library work, not GUI; PLAN.md points here.

**Why.** One sample's shifts come from several lists: H and N from the HSQC, CA and CB from the
HNCACB and CBCACONH, C from the HNCO, side chains from others. The same protein is measured
under several conditions (temperature, pH, ligand). Comparisons, series values for the tracker,
HDX (pH, temperature) and the fits all need the conditions, and a BMRB deposition needs exactly
this structure.

**Model**, following NMR-STAR's categories so that writing STAR later is direct:

| object | holds | STAR |
|---|---|---|
| molecule | name, sequence with its first number (`Sequence`), construct notes (tags, mutations) | entity |
| sample | molecules with isotope labelling and concentration, ligands and their concentrations, buffer, solvent (H2O/D2O fraction) | sample |
| conditions | temperature (set and, where known, calibrated), pH (or pH* in D2O), ionic strength | sample conditions |
| experiment | dataset, experiment type (HSQC, HNCACB...), spectrometer frequency, sample, conditions | experiment list |
| peak list | belongs to an experiment | spectral peak list |
| shift list | one per sample + conditions, made from its experiments' lists | assigned chemical shifts |

- One sample can have several sets of conditions (a temperature series is one sample at seven
  temperatures). A titration is a set of samples that differ in ligand concentration.
- The tracker's series values come from here when they are set (temperature, pH,
  concentrations), instead of being typed per series.
- **Shift lists:** each atom's shift from every list that carries it, with where each value
  came from (list and peak). Values from different lists that disagree by more than a
  tolerance are flagged, never silently averaged. Shifts from different samples or conditions
  are never merged.
- **Comparing two sample + conditions sets** (for CSP) shows which factors differ between
  them, and warns when more than one does (one effect at a time, as in the owner's CSP
  analyses: binding within one variant, mutation within one state).

**Where values come from.** The user enters or confirms them; nothing is guessed silently.
Suggestions can come from:
- Bruker `acqus`: spectrometer frequency, set temperature (`TE`), pulse program (a suggested
  experiment type);
- NMRViewJ `.par` properties (`protcon`, `ligcon`);
- another sample record, copied and changed (the next point of a titration).

The owner's own sample-preparation spreadsheet is a personal method, not a general format, so
NMRawr does not read it (owner, 14 Dec 2026); scripts for the owner's data can turn it into
sample records.

The set temperature is not the sample temperature (FimH runs years apart at one set
temperature differed by about 4 K; PLAN.md, HDX), so a calibrated temperature is a separate
field.

**Titration table** (proposal, owner's suggestion 14 Dec 2026). A general version of what the
owner's sheet does, for planning a titration and as the input to a Kd fit (phase 4):
- **Planning:** from the starting volume and protein concentration, the ligand stock
  concentration and the target ratios, the volume to add at each point and the resulting
  concentrations, with the dilution of the protein. A reverse titration (protein into ligand)
  and separately made samples per point are handled too.
- **Estimated saturation:** the fraction of protein bound at each point for one or more
  assumed Kd values, for 1:1 binding (quadratic: fb = ((P + L + Kd) - sqrt((P + L + Kd)^2 -
  4 P L)) / 2P, with P and L the total concentrations). This shows before the experiment
  whether the points cover the curve, and after it whether the tracker's estimated progress
  matches a single-site curve.
- **After the experiment:** the table's actual concentrations become the samples of the
  series (one sample record per point), so the tracker's series values and the Kd fit read
  them from there. Values the experiment deviated from are corrected in the table, which
  keeps planned and actual apart.
- Shown in the main window as an editable table with a small plot of fraction bound against
  ratio; saved as CSV beside the sample records.

**In the window:** a "Samples" panel in the main window, as a tree: sample, its conditions, the
experiments (datasets) under them, and their lists. Datasets and lists are dragged onto a
sample and conditions. Sample and conditions are edited in a form. The shift list for a
sample + conditions is shown as a table (residue by atom), with each value's source and the
conflicts flagged.

**Files.** A sample record (TOML) per sample: its molecules, components, conditions and the
experiments and lists assigned to it. By default it is saved beside the data, as other files
are. It can be reused across sessions and projects.

**BMRB deposition (later).** From these records: entity, sample, sample conditions,
experiment list, spectral peak lists and assigned shifts as NMR-STAR v3 (pynmrstar, already a
dependency), and NEF. The helper lists what a deposition still needs (authors, citation,
spectrometer and software details), and checks the file with pynmrstar's validation before
upload.

### Series: the part track review needs first

Agreed with the owner and built, 16 Dec 2026 (`nmrawr.series`, without Qt; the Series tab
of each Spectra window's analysis flyout, `gui.analysis`). Only what track review needs comes
first; the full sample records above come later. Owner's answers: points left out of the track
stay in the series; a hand list stays with its point; the series is its own file (below,
"File"); the series belongs to a Spectra window, since the window groups the datasets
analysed together (first built as a frame in the main window, moved the same day); a window
is the starting point of a series but holds none until the user starts one; one series per
window for now (whether a window can hold two, such as WT and L34K overlaid, is to be worked
through).

**What the tracker needs:** the points in order, each point's dataset and peak list, and a
value per point for the progress (temperature, ratio, concentration, pH). Those values are
needed only when the progress follows them (`track_series(progress=values)`). That is a
**series**:

| field | holds |
|---|---|
| name | "FimH L34K temperature" |
| sample | the sample label only ("FimH L34K"), for titles and later for the sample records |
| factor | temperature (K), ratio (ligand : protein), concentration (µM), pH, time (min, s or h; HDX: "Times" below), or none (order only) |
| t0 | time only: when the exchange started, with its zone (`2026-10-19 09:19:42 -0700`) |
| points, in order | name (the tracker's `peaklist` key), dataset, peak list (the one the tracker links; either may be missing), hand list (optional), value, and "in the track" (yes/no) |

- **A hand list stays with its point** (owner, 16 Dec 2026), beside the list the tracker
  links. It is not replaced by the tracker's output. It serves three uses: the seeds at the
  reference point, a comparison with the tracks, and, when the user asks, fixed links.
  Disagreements in the comparison are shown, not taken as tracker errors, because a hand list
  may hold peaks that were not moved, or that were copied forward from an earlier point.

- **Order** is the table's order: the order the datasets were selected in, then Sort (by
  value; equal values keep their order, so a repeat stays after the first) and Up/Down.
  Points are named after their files to start; Name gives short names from the values
  ("283K", "2", "pH 6.5"; a repeat "298K (2)").
- **Points left out of the track** (owner, 16 Dec 2026: as proposed) stay in the series,
  appear in overlays and are skipped by the tracker. The data have such points in each kind of series:
  - FimH L34K Oct 2026: expno 9 is 298 K again, after 313 K, a check that the heating did not
    change the sample;
  - `cnAD_ABD1_chsqcRatio3p1` sits beside `...3p1b` and `...3p1fullSW`;
  - `cnAD_ABD123_...Ratio2p0` sits beside `...Ratio2p0sum2`;
  - an expno marked with an "x" (a bad run).

  Two points with the same value can't both be in the track, and the window says so.
- **The progress default follows the factor**, as in "Tracker options": values for
  temperature and pH, "shared" for ratio and concentration (the values are still shown and
  used for the order), and equal steps for none. An infinite ratio (`RatioInf`) orders last
  and can't serve as a progress value. If the user picks "values" anyway, the window says so.
- **The temperature is the set temperature.** The calibrated temperature belongs to the
  sample records (above). The tracker needs only the order and the spacing.

**Suggested values, never applied silently.** New and Suggest fill a column of suggestions
beside the values, each with its source in the tooltip; Accept takes those of the points
selected (all when none is), and a value can be typed (`inf` too). A value's source is kept
in the file (`source`; empty when typed). Other sources that say otherwise are named, and the
suggestion is marked "!" (a name saying `283K` on expno 3, whose acqus says 288 K). New also
chooses the factor most files suggest a value for, among those whose values differ from point
to point (a temperature the same at every expno is not what the series changes); a run of
Bruker expnos that differ in nothing else is taken for a time series. Sources, in the order
they are tried:
- Bruker `acqus` `TE`: when the dataset's name ends `_N` and a folder `N` with `acqus` sits
  beside it. In FimH Oct 2026, `fimH_L34K_temp_1.nv` … `_9.nv` match expnos 1–9 (277.9958 K
  rounds to 278.0 K; the precise value goes in the tooltip);
- a number in the file name: `283K`, `Ratio0p567` (p = decimal point), `RatioInf`. Any letters
  after the number (b, fullSW, sum2) are shown, so repeats are visible;
- NMRViewJ `.par` properties `protcon` and `ligcon` (ratio ligcon / protcon, concentration
  ligcon). These are rare: 8 files in the test data, all from `synthetic_cAD`.

None of these is right every time: the owner names files by hand, and the same data may be
processed twice under two schemes (FimH Oct 2026: `temp_3.nv` and `temp_288K.nv`). So the
source is always shown.

**Times** (owner, 16 Dec 2026: from acqus with a start time the user gives, or from a table;
built the same day). A time series (HDX) has two sources, both suggestions as above:
- **a table of times** (Times from table...: CSV or tab separated), chosen by the user, so
  tried first. The user picks the column naming the points (`expno`, matched with the
  dataset's `_N`; else a dataset's file name, with or without its suffix, or a point's name),
  the time column and its unit (s, min, h), each guessed from the column names: the analysis
  folders' `times_<sample>.csv` (`expno`, `t` in s) need no change. A point named twice with
  different times is left out and logged, not resolved. The table is not saved with the
  series; each value accepted keeps its source;
- **the Bruker acquisition time, from t0**: the middle of the expno's recorded scans (`DATE` in
  `acqus` to the end of `zg` in the audit trail; `hdx.read_bruker_times`) minus t0. t0 is
  typed by the user (the mixing or resuspension time; never taken from the titles, which have
  been copied between sets) and saved in the series; typed without a zone it takes the zone
  of the first expno's audit trail (-0700 in Oct 2026), and is shown with it. An expno whose
  audit trail says "acquisition aborted" is marked "aborted".

Where both give a time and they differ by more than a second (or 0.1 %), the table's is
suggested and the Bruker one is named with its value. The unit can be changed, converting the
values. Points at or before t0 (the H2O reference, expno 1 of the 50 % sets) are named under
the table, since a decay fit needs positive times.

**File** (owner, 16 Dec 2026: its own file, option A). A series is saved as its own small
file, by default beside the data (`<name>.series.toml`), not in the session (sessions hold only
the view, principle 3) and not inside the tracker project: one series can be tracked several
ways (another reference point, with or without spectra) without copying it, a corrected value
reaches every run, and overlays, temperature coefficients and Kd fits use it without a
tracker project. The tracker project (step 4, "Files") refers to the series by path and holds
only the tracker's settings; the decisions are their own CSV. Paths in the series are relative
to its file when they lie in its folder or below (else absolute), and the folder it was saved
in is written too, so a series file moved on its own still finds its data. A notebook reads
it with `nmrawr.series.read_series`. TOML is read with Python's `tomllib` and written by
NMRawr itself (the file is flat), so no new dependency. Later, when sample records exist, a
series can take its values from them instead of having them typed.

```toml
# NMRawr series (docs/GUI.md, "Series")
format = "nmrawr series"
version = 1
name = "FimH L34K temperature"
sample = "FimH L34K"
factor = "temperature"
unit = "K"
folder = "/data/tuttle/nmrdata/FimH/TempTitr_Oct2026/FimH_L34K_tempTitr"

[[point]]
name = "278K"
dataset = "fimH_L34K_temp_1.nv"
value = 278.0
source = "acqus TE 277.9958 (expno 1)"

[[point]]
name = "298K after"
dataset = "fimH_L34K_temp_9.nv"
value = 298.0
track = false
note = "return to 298 K after 313 K"
```

**In the window:** the Series tab of the window's analysis flyout (Analysis, at the right end
of the toolbar; the whole height of the window, widened by its edge, floated and docked again):
- before a series: Start series (the window's datasets in order, the factor most files suggest
  a value for, suggestions shown) and Open series... (a file whose datasets join the window;
  File, Open series... in the main window opens one in a new window);
- name, sample and factor (time: its unit, and a row with t0 and Times from table...); the
  points as a table (shown, point, dataset, peak list, hand
  list, value, suggestion, in track); the peak list and hand list cells choose among the open
  lists that have files, and Peak list... and Hand list... take any file; files not found are
  red;
- **the window's datasets are the points, in the window's order**: a dataset added to the
  window is added as a point (no value), one taken out goes, moving one in the window (the
  Contours tab's Up and Down) moves its point, and Sort, Up and Down in the series order the
  window. A point whose dataset was not found or not read stays, marked;
- colours: the points in the track from the window's palette in series order (the palette
  chosen for the factor when the series starts or the factor changes: temperature, or
  titration for ratio and concentration), the points left out grey (proposed dashed; grey
  needs no new line style); colours set by hand are kept until then;
- what stops the series being tracked, under the table (`Series.problems`);
- Save, Save as..., Close series (the datasets stay); the flyout's title marks unsaved
  changes, and closing the window or quitting asks about them;
- a session keeps the window's series by its file (relative and absolute, as datasets) and
  whether the flyout is shown; the session's colours are kept when it opens;
- Not built: dragging rows and dropping lists on cells (Up/Down and the choices above do it).

**Which points are drawn** (owner, 16 Dec 2026: HDX series of hundreds of spectra; the usual
view of them is a sample in log time, N spectra spaced on a log or linear scale): the shown
column (the dataset's "shown" in the Contours tab), and All, In track, and Sample: N points of
the track spaced log or linear along their values (along the order when the factor is none or
a value is missing; `Series.sample_points`, `series.sample_indices`), always the first and
the last, each point once. Log spacing is of the values themselves when all are positive
(times after mixing), else of the distance from the first plus the smallest step.

**Stepping through the points** (built 22 Dec 2026): comma and full stop in the Spectra
window (`<` and `>`, Shift on most keyboards: 10 at a time), the toolbar's Dataset - and
Dataset +, and the Series tab's `<` and `>` draw the previous or next dataset alone; "step
shows N" draws N in a row. It is the window's (`SpectraWindow.step_datasets`), so it works
without a series; with one, the window is in series order, so a step is the next point, its
row is selected in the table, and the status bar gives its value ("dataset 31 of 606:
L34K_Mannose_hdx50_31 (157.196 min)"). A step goes on from the datasets the last step drew;
after the shown datasets are changed otherwise (by hand, All, Sample), from the first one
shown. It stops at either end.

**Pinned datasets** (owner, 22 Dec 2026: any datasets the user chooses, as references): any
number of datasets can be pinned, in the Contours tab's "pinned" column or with Pin and Unpin
on the series table's right-click menu (the points selected; the shown column says "pinned").
A pinned dataset is drawn at every step beside the one stepped to (the H2O reference of an
HDX series, say), and shown at once when pinned. Pinned is a contour setting, so a session
keeps it; the series file does not. It is not the tracker's reference point (step 4), which
is chosen separately. Sample, All and In track ignore it. On the 606 L34K spectra: 70 ms a step to a spectrum not yet
read, 24 ms back to one read.

**Hundreds of spectra** (built 16 Dec 2026; `tests/test_gui_many.py`). Before, every dataset
was read whole on opening (10 ms to read and 14 ms for the noise per Oct 2026 HDX spectrum,
1 MB of data each), and a window rebuilt its tables for each dataset added: 25 s for a window
of 100, growing as the square. Now:
- **Opened by its axes, read when needed.** Opening a `.nv` reads its header and `.par` only
  (`io.read_spectrum_axes`; the file's size is still checked); the data, the noise and the
  largest value are read the first time something needs them (drawing, the intensity readout,
  picking). Other formats (NMRPipe, `.ucsf`) are read whole on opening, as before. A file
  gone or changed in size since it was opened is reported once (log, status bar, "cannot be
  read" in the main window's noise column) and its dataset is not drawn.
- **A memory limit** (`Workspace.memory_limit`, 1 GiB by default; not yet a setting): after
  each read, the data of the datasets used least recently and shown in no window are dropped
  until the rest fit, and read again when needed. Their noise and largest value are kept.
- **A window given more than 40 datasets at once** (`LIST_ALL`) shows 10 of them
  (`SHOW_AT_START`), spaced on a log scale along the order (the first and the last always),
  and says so in the log and status bar; only those are read. A dataset added to a window
  that already holds datasets is shown, as before. A dataset added hidden gets its levels
  (automatic level and contours, as any dataset added) when it is first drawn
  (`ContourSettings.pending`; kept by sessions).
- **A large window's tables list the datasets shown** (Contours and View tabs), with "List
  all N" to list them all; the panel's buttons, Select all/none and the window's level and
  plane keys change only the datasets listed. Showing points from the series (Analysis) adds
  their rows.
- Datasets are added to a window in one step (one rebuild), and opening many files gives one
  error message for those that cannot be read.

Measured with the 606 L34K 50% D2O spectra: opening 0.2 s, a window 0.6 s (10 read), Start
series 0.5 s, Sample 12 0.4 s, List all 1.8 s. Stepping through the points: built (above).
Not built: levels set for every dataset at once in a large window (Same as current changes the
listed ones; the others get their automatic level when first shown); the memory limit as a
setting.

The "Track" panel (step 4) then takes a series, and the reference point is one of its points.

**Not in this step:** molecules, concentrations of each component, buffer, a second factor
(pH and temperature together), shift lists, the titration table, BMRB.

**Names: dataset, peak list, sample, conditions** (agreed with the owner, 14 Dec 2026). The
word "sample" means different things in different places:
- a **dataset** is a spectrum file (`fimH_WTMann_temp_3.nv`);
- a **peak list** is a file too, with a descriptor the user gives;
- to a user, the **sample** is the general label for the data ("FimH WT + mannose"), shared by
  its datasets and lists;
- NMR-STAR's **sample** is the full description (every component with its labelling and
  concentration, the buffer, the solvent). NMR-STAR keeps temperature, pH and pressure apart,
  in **sample conditions**, and each experiment names both.

Proposal:
- Each dataset and each peak list has its file and a display name (the file name until the
  user gives a descriptor), and refers to a sample and a set of conditions.
- A **sample** starts as just its label. The details NMR-STAR needs are filled in when wanted
  (for a deposition, the writer lists what is missing), so labelling the data costs nothing.
- **Conditions** are separate, as in NMR-STAR: the FimH WT + mannose temperature series is one
  sample under nine conditions, with nine datasets and nine lists.
- The peak table column that was called `sample` holds the peak list's name, not a sample
  label (they were the same in the notebooks, one list per sample, but not in a series). It is
  now `peaklist`, not `list` (a Python built-in name), matching `io.read_peaklist`. A peak table
  can carry the sample label and conditions as extra columns when they are known.

Done (Dec 2026, PLAN.md "Decisions"): the column and the functions, arguments and attributes
named after it are renamed; the old names still work with a deprecation warning. The notebook
reference code is not edited (the regression tests map the name). The owner's analysis scripts
mostly read `["sample"]` from tables NMRawr returns; those lines need `"peaklist"` (a
KeyError otherwise, so nothing goes wrong silently).

## Editing tracks

Every action writes a decision; none edits the tracker's output directly.

| action | what you do | decision |
|---|---|---|
| confirm | key or button on a selected link | link fixed to its current peak |
| re-link | in selection mode, click another peak at that point | link fixed to that peak |
| no peak | key or button | the track has no peak at that point: a placeholder at the prediction with the spectrum's value there, or a plain gap (an option, owner) |
| place by hand | put a crosshair on the position, then "place" | a user peak at that position, fixed to the track |
| swap | select two tracks and a point | the two tracks exchange peaks from that point on (or at it only) |
| label | edit the track's label | label set on the track |
| reviewed | key | link marked as checked without change (it is fixed only if confirmed) |

- **Undo and redo** step through the decisions.
- **Recalculate** runs in a worker thread and the window stays usable. Afterwards the window
  lists what changed (links that moved, confidences that crossed the threshold).
- A decision the run could not honour (its peak is gone after re-picking, it conflicts with
  another) is flagged in the decision list, never dropped.

## Tracker options

Which `track_series` options the window shows (agreed to start with, owner). Most are
technical and will rarely change from their defaults (owner), so only the first group is on
the "Track" panel. Everything else is in an "Advanced settings" section that opens from it,
closed by default and showing which values differ from the defaults.

**Set up for every series (on the "Track" panel):**

| option | what it does | default |
|---|---|---|
| reference, seeds | the point whose list carries the labels, and that list (or the picked peaks there, unlabelled) | the point with an assigned list |
| progress | how far along its path each peak should be at each point: "shared" (estimated; one binding event), the series values (temperature, pH, concentrations; each group its own curve), or equal steps | shared for titrations, values for temperature and pH |
| spectra | with spectra loaded, peaks are looked for again near the predictions, and placeholders get the spectrum's value | on when spectra are open |

**Advanced settings, adjust when needed:**

| option | when to change it | default |
|---|---|---|
| `repick_threshold` | how far into the noise re-picking near predictions goes | 3 x noise |
| `scale_x` | heteronucleus weight in distances, if your group uses another 15N weight | 15N / 5, 13C unscaled |
| anchors | expected positions from a related construct's titration, for series whose residues do not share one binding curve; never fixes a link | none |
| `resolution` | peaks closer than this (combined ppm) count as overlapped and may be shared by tracks; raise for broad lines | 0.02 |
| `max_cluster` | most tracks on one peak | 4 |
| `fast_scale` | titrations where binding residues move much further than the rest; helped ABD1 + cAD and nAD + ABD1, slightly worse on FimH temperature | off ("auto" to use) |
| `starts` | try 3 starting arrangements and keep the cheapest; cut FimH's confident errors from 7 to 1, for 3.8 s instead of 2.3 s | 1 |
| `leftover`, `min_left` | extra unlabelled tracks for peaks no seed claims (side chains, missing residues, minor peaks in slow exchange), kept if at this many points | on; half the series, at least 3 |

**Advanced settings, doubt checks (on/off; they lower confidences and never change a link):**

| option | what it flags | default |
|---|---|---|
| `doubt_shared` | a track held on a shared peak while another path, through peaks no track explains, would continue it about as well | on |
| `intensity_doubt`, `weak_fraction` | links to weak peaks; shared peaks that lose a member's share of intensity | on, 0.25 |
| `max_fold`, `fold_doubt` | series with different spectral widths, where a track's fold is unknown | 2, 0.5 |

**Not in the window:** `gap`, `share_cost`, `max_iter`, `edge_cost`, `anchor_spread`. These
tune the cost model, are hard to judge from the window, and changing them has not helped on
the test series. They can be set in the project file (for a notebook user), and the window
says when one differs from its default.

## Files

- **Series file** (`.series.toml`, built 16 Dec 2026; owner: its own file): see "Series: the
  part track review needs first".
- **Project file** (TOML, as hxex): the series it tracks (by path), picking settings,
  reference and seeds, tracker options. Paths relative to the project file where inside its
  folder.
- **Decisions table** (CSV): one row per decision: track identity (label, or seed peak list and
  peak), peak list, action, peak number and position (so a decision can be matched again by
  position after re-picking), and when it was made. The library reads it and passes it to
  `track_series`.
- **Session file** (`.nmrsession`; built 15 Dec 2026, before the peak lists, at the owner's
  choice): see "Sessions". A tracker project will be referred to from the session; it is not
  part of it.
- **Output:** one `.xpk` per spectrum (`TrackResult.peak_table` with the comments it writes
  now), the track summary table (CSV), and figures through `plots`.
- **Where (owner):** chosen when saving; by default beside the data.
- Contour settings could start from NMRViewJ's `.par` files where they exist. 398 of the
  `.par` files under `nmrdata` (first 400 checked) carry `lvl`, `posneg`, `poscolor`,
  `negcolor`. What `lvl` means in data units still has to be checked before using it.

## Library work the GUI needs

None of this needs Qt. Each piece can be built and tested before the window.

1. **Fixes by position.** `fixed` takes picked peak numbers only. The GUI also needs: no peak
   at a point (placeholder or gap), and a position given by hand or from other data (PLAN.md,
   phase 2: "the tracker keeps a position given that way").
2. **User peaks:** peaks added by hand, merged into the picked peaks with their own numbers
   and source `user` (TRACKER.md's output section already names that source, the code calls it
   `fixed`; settle one name).
3. **Decisions table:** reading and writing it, turning it into `fixed`, and matching
   decisions to peaks again after re-picking (by position, within a tolerance, reporting what
   does not match).
4. **Stable track identity across runs:** by label, or by seed sample and peak for unlabelled
   tracks. Leftover tracks get numbers anew each run, so a decision on one needs a peak it
   holds.
5. **Why a link is doubted:** a `reason` per link (weak peak, alternative path, shared peak,
   off progress, ridge, NHD, fold unknown, carried from an earlier doubt). The confidence is
   computed from these now but the reason is not kept.
6. **Candidates per link:** the peaks near the prediction with their probabilities, which the
   confidence is computed from, so the window can show them.
7. **Hand lists as decisions** (TRACKER.md, "Confidence": hand lists at some points fix the
   links they carry): one function used both for `.xpk` read back from NMRViewJ and for hand
   lists given at the start.
8. **Views of 3D data:** a plane, a projection, and strips at a peak list's positions, as
   arrays with their axes (`Spectrum` objects), so notebooks get them too; expected CA/CB
   shifts per strip from an assigned list or BMRB entry.
9. **Figures from a view:** a `plots` function that draws a described view (datasets, region,
   levels, colours, tracks, strips) with matplotlib, used by the window's export and by
   notebooks. `plot_track_overlay` already does most of this for 2D overlays.
10. **`.xpk` round trip:** writing an edited list keeps each unchanged peak's fields as read
    (`read_xpk_file` keeps them; `write_xpk` writes `.B`, `.E`, `.J`, `.U` and flags with
    defaults). Built 16 Dec 2026: `io.write_xpk_peaklist` writes a `PeakList` of any number of
    dimensions, each field as read where its value is unchanged (in its original text) and
    edited values new; every readable `.xpk` among the first 400 under `nmrdata` is written
    back field for field as read.
11. **Lists with more than two dimensions** kept whole (3D peak lists for strips and 3D
    peaks); `read_xpk` chooses two dimensions (`choose_dims`). Built 15 Dec 2026:
    `nmrawr.peaklists.PeakList` keeps every dimension (name, nucleus, frequency; per peak a
    label, shift and width in each, labels as written, so one in the heteronucleus column only
    is kept) with the list's peak table alongside (None for a list without a proton and a
    heteronucleus dimension, such as 1H-1H). `io.read_peaklists_nd` reads `.xpk` and Sparky
    lists whole; NMR-STAR and NEF lists as two dimensions for now. Nuclei come from the
    dimension names, else the header's frequencies (`spectrum.infer_nuclei`, shared with the
    spectra), and for Sparky from the atoms assigned in each dimension. Every readable `.xpk`
    among the first 400 under `nmrdata` (3D ones among them) reads whole with each nucleus
    known, and its peak table is the one `read_xpk` gives.
12. **Slices through a peak** (row and column at its position, per spectrum) with the
    picker's Gaussian, for the inspector and for notebooks.
13. **Samples, conditions and experiments** ("Samples and conditions"): the objects, the
    sample record file, suggestions from `acqus` and `.par`.
14. **Shift lists per sample + conditions:** made from several lists, with the source of each
    value and the disagreements flagged.
15. **NMR-STAR v3 writing** from the sample records (the deposition helper, later). NEF
    peak-list writing comes first, as NMRawr's own list format ("Peak lists", "Writing").
16. **Titration table:** volumes and concentrations per point with dilution, planned and
    actual, and the fraction bound for assumed Kd values (1:1); the samples of a series made
    from it.

## Toolkit

**Decided (owner, 14 Dec 2026): PySide6 + pyqtgraph.** The comparison below is kept for the
reasons.

**Figure export.** A window's current view (datasets, zoom, levels, colours, tracks,
crosshairs if wanted) can be exported as SVG, PDF or PNG. The view is drawn again with
matplotlib from the same contour lines (contourpy), so the figure matches the screen and the
vector formats are publication quality. Rendering is done by `plots` in the library, so a
notebook can make the same figure from a saved session. A quick PNG of the window as shown
(Qt's screen grab) is also available. pyqtgraph has its own SVG exporter, but it handles large
path items less reliably, so it is not the main route.

The window is built on Qt for Python (PySide6, LGPL-3), as hxex's is. It runs on Windows,
macOS and Linux from the usual Python packages, and supports any number of separate windows.
hxex requires 6.8 or later (Qt's long-term support release; 6.10 would drop macOS 12 and older
Linux). The choice was what draws the spectra inside it. hxex draws matplotlib figures as
SVG, not pyqtgraph, so either way the spectrum drawing is new.

| | pyqtgraph | matplotlib | vispy |
|---|---|---|---|
| licence | MIT | PSF-style (BSD-like) | BSD |
| draws with | Qt's own painter, on the CPU (OpenGL optional, off) | its own renderer, on the CPU | OpenGL, on the graphics card |
| Windows, macOS, Linux | yes | yes | yes, but macOS's OpenGL is old and no longer developed by Apple |
| remote desktop | works: needs no graphics card; speed follows the remote machine's CPU and the connection | works, slowly | often a problem: remote sessions may have no OpenGL, or a slow software one |
| speed | made for live interaction; about a million line points expected to pan smoothly (to be measured) | 0.8 s per redraw of 7 spectra here: panning lags | fastest |
| contours | its built-in contour item is slow, so contours are drawn as paths from contourpy | built in | none built in; paths from contourpy |
| crosshairs, linked views, zoom by mouse | built in | to be written (blitting) | to be written |
| figure quality | screen only | publication figures (already `plots`) | screen only |
| maintenance | small team, active | large, long-lived | small team |

Chosen: **PySide6 + pyqtgraph**, with OpenGL off so it runs on remote desktops, contours from
contourpy, and figures from `plots` (matplotlib). It becomes an optional `gui` extra, as in
hxex, and `pytest-qt` goes into `dev` for tests. All the licences are compatible with GPL v3.

## Order of work

No separate speed test; the first prototype checks the speed (owner, 14 Dec 2026). Before it,
the peak table column `sample` was renamed to `peaklist` ("Names").

1. **Prototype:** the start of the real viewer, in the package. Open datasets, separate
   Spectra windows, contour levels, crosshairs, the keys, a 3D plane stepped through. It logs
   redraw times while panning, zooming and stepping. Tested on the FimH overlay (7 spectra)
   and a 3D here, and by the owner on macOS, Windows and a remote desktop (only the Linux
   workstation can be tested here). If drawing is too slow somewhere, there are fixes within
   pyqtgraph, none of which changes the toolkit:
   - fewer levels in a whole-spectrum view;
   - no line pieces smaller than a pixel;
   - a picture of the window while panning, with the contours drawn again once it stops;
   - OpenGL where the machine has it.

   **Status (14 Dec 2026).** Built in `nmrawr.gui`, as described in its module notes:
   - open datasets (each read once);
   - separate Spectra windows, with series colours;
   - per-dataset contour settings in a table (the Contours tab of the settings panel, which
     the toolbar's Settings button shows and hides);
   - two crosshairs, placed and dragged with the mouse and shared by nucleus, with a status
     line readout of ppm, Hz and intensities;
   - the Set 1 and Set 2 key maps and toolbar buttons;
   - scrolling, Shift + scroll, Ctrl + scroll and Alt + scroll;
   - the View tab (14 Dec 2026, from viewer step 2): the window's axes by nucleus (x, y, z;
     one nucleus may be on two axes), typed ranges and quick ranges, "linked" boxes for the
     crosshairs, an overview and a z bar, and z as a ppm range: one plane or a stack of every
     plane in it, matched by ppm across 3Ds; per dataset, an x, y and z dropdown of its
     dimensions (any may be chosen, owner: a dimension whose nucleus differs from the window
     axis is marked, which also mends a wrongly labelled one; picking one already used swaps
     them). A dataset without the window's nuclei is listed but not shown, with a message,
     until its dimensions are chosen. Axis titles carry the dimension's label when a nucleus
     is on both (¹H (HN)), or its number when the label is only the nucleus (¹H (dim 2)).
     Dimensions are numbered as NMRViewJ and NMRPipe do, 1 the direct one. By default
     (owner, 14 Dec 2026: every view is useful) dimension 1 is across, 2 up and the planes go
     through 3: 13C-1H planes through 15N for an HNCACB or CBCANH, 1H-1H planes through 15N
     or 13C for a 15N or 13C NOESY, 13C-1H planes through the indirect 1H for an
     HCCH-TOCSY. A stack of the nAD + ABD1 CBCANH over 15N 115-125 ppm (18 planes, 128,000
     vertices) took 0.28 s the first time;
   - contours computed out of the way (14 Dec 2026, after a 3D froze the viewer): up to
     150 ms at once, the rest a slice at a time between window events, drawn as they come,
     with progress ("drawing 12 of 48 planes") and Stop (or Esc) in the status bar; a newer
     request for a dataset (a level step, a plane step, a range) replaces its pending work,
     so scrolling does not queue up recomputes. Drawing stops at 5 million vertices and says
     so (raise the level or narrow the z range). contourpy holds the GIL, so a thread would
     not keep the window responsive; slices do. Measured offscreen on the BARD1 IDR-distal
     HNCACB (256 x 512 x 918; about 0.1 s per plane at any level): all 256 planes stacked
     took 32 s, the window never blocked over 0.26 s; ten scroll notches into the noise
     (over a million vertices per plane) stopped at the limit after 5 planes, in 3 s, with
     one 1 s block to draw what was there. Before, the same froze the viewer for minutes and
     took 5.8 GB;
   - a log pane, and a summary of each gesture's redraw times;
   - `nmrawr-gui --bench`, a fixed timed sequence for comparing machines.

   Qt-free parts (`model`, `contours`, `keys`, `timing`) are tested without a display, the
   windows offscreen with pytest-qt.

   Measured here with `--bench` (Linux workstation, offscreen, which is Qt's software painter
   as on a remote desktop; window 1000 x 750):

   | | FimH, 7 spectra overlaid (590,000 vertices) | nAD + ABD1 CBCANH plane |
   |---|---|---|
   | redraw, whole spectrum (also an unchanged view) | 20 ms | 0.5 ms |
   | pan, whole spectrum | 22 ms | 2 ms |
   | zoom in 2 x | 21 ms | 3 ms |
   | pan at 8 x zoom | 17 ms | 3 ms |
   | contour levels one step up | 103 ms (one new level per spectrum) | 4.5 ms |
   | contour levels one step down (cached) | 72 ms | 1.7 ms |
   | plane step, first visit / again | | 16 ms / 1.4 ms |

   On the owner's display, moving the mouse between the terminal and the Spectra window redrew
   the whole overlay each time (38 ms): the view passed the window's activation to pyqtgraph's
   graphics widgets, which repaint everything on it (reproduced offscreen by switching the
   active window). The view no longer passes it on, so switching windows does not repaint the
   spectrum at all (14 Dec 2026). Keeping each contour layer's rendered image (Qt's
   device-coordinate cache) made the other repaints that change nothing cheap (1.4 ms), but was
   taken out the same day: for layers larger than the view, Qt shifts the kept image when
   panning and redraws only the strip uncovered, which left stale and shifted contours after
   wheel pans and level steps (seen by the owner, reproduced offscreen; a test now compares the
   screen with a fresh window). A level step up computes one new level at the top of each
   spectrum (the lines are a fixed number since "to top" was retired): about 5 ms per
   spectrum, as contourpy scans the whole grid for each level.

   So panning the full overlay runs at about 45 redraws per second here, and none of the fixes
   above is needed on this machine. Computing all levels of the 7 spectra afresh takes 0.3 s.
   contourpy holds the GIL, so threads do not help: parallel threads took 0.52 s against 0.28 s
   in series, and contourpy's own threaded algorithm gained 10 %. Lines are therefore cached per
   level. To do: the owner's runs of `--bench` and of the window on macOS, Windows and a remote
   desktop; a real display here (the numbers above are offscreen).
2. **Viewer:** the rest of it: open datasets, separate Spectra windows, linked axes, ranges
   per nucleus, contour controls, crosshairs with the status-bar fields, cursor and selection
   modes, the keys above, figure export, 3D planes, projections, stacks and strips, peak lists (read, show, edit, write),
   peak tables, the peak inspector, and saving and opening sessions (built; "Sessions")
   (library items 8-12).
   Useful alone; none of it needs the tracker.
3. **Samples and conditions:** first the series ("Series: the part track review needs
   first"; owner, 16 Dec 2026; built the same day). Then the model and sample records, the "Samples" panel, shift
   lists per sample + conditions, the titration table (library items 13, 14 and 16).
4. **Track review, read only:** run the tracker or load a result; tracks on the overlay,
   flagged list, track view, the "Track" panel and advanced settings.
5. **Editing tracks:** library items 1-7, decisions, undo, recalculate, the tracker project
   file, `.xpk` output of the tracks.

Test series: FimH temperature (clean, assigned at all 7 points) first, then ABD1 + cAD
(clusters, a fading peak, peaks without signal); for 3D, the nAD + ABD1 CBCANH/CBCACONH.

## Later

- BMRB deposition helper: NMR-STAR and NEF writing from the sample records (library item 15).
- CSP/CSD comparison views (score matrix, pairs, per-residue bars).
- Fits (phase 4): binding curves, pKa, temperature curvature, picked from the track view.
- HDX review: traces, deconvolution groups, classes.
- Assisted assignment on the strips (PLAN.md, "Later, not scheduled").
- A quieter log (owner, 16 Dec 2026: very verbose): fewer INFO lines by default, such as the
  redraw summary per gesture, with the detail kept at DEBUG.
- A right-click menu on the spectrum (owner, 16 Dec 2026). The right button is free there now
  (pyqtgraph's menu is off; a right click or drag does nothing). Contents by mode: in cursor
  mode the view (Copy view, Paste view, View from, Full, zoom about the point), the crosshairs
  at the point, the level steps, the settings panel; in selection mode also the peak under the
  click or the selected peaks (delete, re-centre, label, show in the peak table). Every entry
  also in the toolbar, a tab or a key (a right click alone is easily missed). To decide with
  it: whether right drag gets a use (a zoom box), the menu then opening only on a click
  without movement.

## Questions for the owner

- **Several NMRawr running at once** (owner, 16 Dec 2026: several NMRViewJ sessions are
  usual, sometimes with shared lists, where writing lists has to be explicit, annoyingly so):
  two copies of the program must not overwrite each other's edits to a list silently. Done:
  the question before saving over a file changed elsewhere, and the offer to reload one (see
  "Peak lists", "Files changed by another program"). Not yet, to decide: merging both sets of
  edits when they touch different peaks (asking only about peaks changed in both), and a
  marker file warning that a list is being edited in another copy (only a hint: unreliable
  on network drives).

Raised by the owner after use (16 Dec 2026), to design:
- **Status bar:** done. The crosshair fields follow the owner's layout (see "Crosshairs").
  The draw time stays at the right end, since a sense of it is useful (owner), without its
  cause: "draw 12 ms · contours 35 ms/plane" (see "Drawing").
- **Keys help:** hard to read; to be laid out properly with the custom settings (key map
  editing).

Settled 14 Dec 2026 (owner): start now, with the prototype first and no separate speed test
(PySide6-Essentials and pyqtgraph in the `gui` extra, pytest-qt in `dev`); Option/Alt + left click for the red crosshair; the split between
the "Track" panel and the advanced settings, to start with; the key map with "Set 1" as
default, toolbar buttons, and scrolling as under "Mouse and keys"; the proposals for peak
lists, peak tables, the peak inspector, and the sample and conditions fields, as a place to
start; the names ("Samples and conditions", "Names"): sample as a label first with details
filled later, conditions separate, and the peak table column `sample` renamed to `peaklist`,
before the prototype.
