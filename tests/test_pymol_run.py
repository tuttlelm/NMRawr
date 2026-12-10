# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a generated script in PyMOL 3 (``$NMRTOOLS_PYMOL``, default
``/usr/software/pymol/bin/pymol``); skipped when PyMOL is not there."""

import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from nmrtools import export

PYMOL = os.environ.get("NMRTOOLS_PYMOL", "/usr/software/pymol/bin/pymol")

# residues 1 (Ala) and 2 (Trp, with its indole NE1), numbered as in a structure
PDB = """\
ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00 20.00           N
ATOM      2  CA  ALA A   1      11.639   6.071  -5.147  1.00 20.00           C
ATOM      3  C   ALA A   1      13.164   6.157  -5.104  1.00 20.00           C
ATOM      4  O   ALA A   1      13.756   6.791  -5.978  1.00 20.00           O
ATOM      5  N   TRP A   2      13.773   5.533  -4.098  1.00 20.00           N
ATOM      6  CA  TRP A   2      15.224   5.536  -3.952  1.00 20.00           C
ATOM      7  C   TRP A   2      15.734   6.836  -3.341  1.00 20.00           C
ATOM      8  O   TRP A   2      15.031   7.439  -2.528  1.00 20.00           O
ATOM      9  NE1 TRP A   2      17.990   2.689  -4.570  1.00 20.00           N
END
"""


@pytest.fixture
def pymol():
    if not (Path(PYMOL).exists() or shutil.which(PYMOL)):
        pytest.skip(f"PyMOL not found: {PYMOL}")
    return PYMOL


def test_script_runs_cleanly_in_pymol(pymol, tmp_path):
    (tmp_path / "s.pdb").write_text(PDB)
    tab = pd.DataFrame({"label": ["1.HN", "2.HN", "2.HE1", "9.HN"], "csp": [0.05, 0.1, 0.2, 0.3]})
    export.write_pymol_script(
        export.residue_values(tab, "csp", atoms=None), tmp_path / "s.pml", "s and chain A",
        title="test; semicolon",
    )  # fmt: skip
    check = (
        "from pymol import stored; stored.b = []; "
        'cmd.iterate("s and name CA+NE1", "stored.b.append((resi, name, round(b, 3)))"); '
        "print('B', stored.b)"
    )
    run = subprocess.run(
        [pymol, "-cq", "s.pdb", "s.pml", "-d", f"python\n{check}\npython end"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    out = run.stdout + run.stderr
    assert run.returncode == 0, out
    for bad in ("Error", "Unrecognized command", "Traceback"):
        assert bad not in out, out
    assert "B [('1', 'CA', 0.05), ('2', 'CA', 0.1), ('2', 'NE1', 0.2)]" in out
    assert "1 values found no atom" in out and "resi 9 and name CA" in out
