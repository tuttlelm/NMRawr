# SPDX-License-Identifier: GPL-3.0-or-later
import os

import pytest

from nmrtools import io
from nmrtools.sequence import apply_sequence

# entity numbered 1-5 by BMRB, 11-15 by the authors
STAR = """data_test

save_entity_1
   _Entity.Sf_category   entity
   _Entity.Sf_framecode  entity_1
   _Entity.ID            1
   _Entity.Polymer_type  polypeptide(L)

   loop_
      _Entity_comp_index.ID
      _Entity_comp_index.Auth_seq_ID
      _Entity_comp_index.Comp_ID
      _Entity_comp_index.Entity_ID
      1 . MET 1
      2 . TRP 1
      3 . ASN 1
      4 . ARG 1
      5 . PRO 1
   stop_
save_

save_assigned_chem_shift_list_1
   _Assigned_chem_shift_list.Sf_category  assigned_chemical_shifts
   _Assigned_chem_shift_list.Sf_framecode assigned_chem_shift_list_1
   _Assigned_chem_shift_list.ID           1

   loop_
      _Atom_chem_shift.ID
      _Atom_chem_shift.Entity_ID
      _Atom_chem_shift.Comp_index_ID
      _Atom_chem_shift.Auth_seq_ID
      _Atom_chem_shift.Comp_ID
      _Atom_chem_shift.Atom_ID
      _Atom_chem_shift.Val
      _Atom_chem_shift.Assigned_chem_shift_list_ID
      1  1 1 11 MET H    8.50  1
      2  1 1 11 MET HE   2.05  1
      3  1 2 12 TRP H    8.10  1
      4  1 2 12 TRP N    120.1 1
      5  1 2 12 TRP HE1  10.1  1
      6  1 2 12 TRP NE1  129.0 1
      7  1 3 13 ASN H    8.30  1
      8  1 3 13 ASN N    118.0 1
      9  1 3 13 ASN HD21 7.50  1
      10 1 3 13 ASN HD22 6.90  1
      11 1 3 13 ASN ND2  112.0 1
      12 1 4 14 ARG HE   7.20  1
      13 1 4 14 ARG NE   85.0  1
      14 1 5 15 PRO CA   63.0  1
   stop_
save_
"""

NEF = """data_nef_test

save_nef_nmr_meta_data
   _nef_nmr_meta_data.sf_category      nef_nmr_meta_data
   _nef_nmr_meta_data.sf_framecode     nef_nmr_meta_data
   _nef_nmr_meta_data.format_name      nmr_exchange_format
   _nef_nmr_meta_data.format_version   1.1
save_

save_nef_molecular_system
   _nef_molecular_system.sf_category   nef_molecular_system
   _nef_molecular_system.sf_framecode  nef_molecular_system

   loop_
      _nef_sequence.index
      _nef_sequence.chain_code
      _nef_sequence.sequence_code
      _nef_sequence.residue_name
      _nef_sequence.linking
      1 A -1 GLY start
      2 A 0  SER middle
      3 A 1  TRP middle
      4 A 2  GLN end
   stop_
save_

save_nef_chemical_shift_list_default
   _nef_chemical_shift_list.sf_category   nef_chemical_shift_list
   _nef_chemical_shift_list.sf_framecode  nef_chemical_shift_list_default

   loop_
      _nef_chemical_shift.chain_code
      _nef_chemical_shift.sequence_code
      _nef_chemical_shift.residue_name
      _nef_chemical_shift.atom_name
      _nef_chemical_shift.value
      A 0  SER H    8.2
      A 0  SER N    116.0
      A 1  TRP H    8.0
      A 1  TRP N    121.0
      A 1  TRP HE1  10.2
      A 1  TRP NE1  129.5
      A 2  GLN HE2x 7.5
      A 2  GLN HE2y 6.8
      A 2  GLN NE2  112.0
      A @5 .   H    7.7
   stop_
save_

save_nef_nmr_spectrum_hsqc
   _nef_nmr_spectrum.sf_category     nef_nmr_spectrum
   _nef_nmr_spectrum.sf_framecode    nef_nmr_spectrum_hsqc
   _nef_nmr_spectrum.num_dimensions  2

   loop_
      _nef_spectrum_dimension.dimension_id
      _nef_spectrum_dimension.axis_unit
      _nef_spectrum_dimension.axis_code
      1 ppm 1H
      2 ppm 15N
   stop_

   loop_
      _nef_peak.index
      _nef_peak.peak_id
      _nef_peak.volume
      _nef_peak.height
      _nef_peak.position_1
      _nef_peak.position_2
      _nef_peak.chain_code_1
      _nef_peak.sequence_code_1
      _nef_peak.residue_name_1
      _nef_peak.atom_name_1
      _nef_peak.chain_code_2
      _nef_peak.sequence_code_2
      _nef_peak.residue_name_2
      _nef_peak.atom_name_2
      1 1 . 1000 8.21  116.1 A 0 SER H   A 0 SER N
      2 2 . 900  10.21 129.4 A 1 TRP HE1 A 1 TRP NE1
      3 3 . 500  7.70  118.0 . . . .     . . . .
   stop_
save_
"""


@pytest.fixture
def star_path(tmp_path):
    p = tmp_path / "prot.str"
    p.write_text(STAR)
    return p


def test_nmrstar_author_numbering_and_side_chains(star_path):
    d = io.read_nmrstar(star_path)
    t = d.table
    assert set(t["sample"]) == {"prot"}
    # Met H has no N shift, Met HE is a methyl, Arg has no backbone N, Pro has no H
    assert t["label"].tolist() == ["12.HN", "12.HE1", "13.HN", "13.HD21", "13.HD22", "14.HE"]
    assert t["resname"].tolist() == ["W", "W", "N", "N", "N", "R"]
    assert t.set_index("label").loc["13.HD22", "ppm_x"] == 112.0
    seq = d.sequences["1"]
    assert (seq.residues, seq.start) == ("MWNRP", 11)
    out = apply_sequence(t, seq)
    assert (out["resname"] == t["resname"]).all()


def test_nmrstar_entity_numbering(star_path):
    d = io.read_nmrstar(star_path, numbering="entity")
    assert d.table["resid"].tolist() == [2, 2, 3, 3, 3, 4]
    assert d.sequences["1"].start == 1
    with pytest.raises(ValueError, match="numbering must be"):
        io.read_nmrstar(star_path, numbering="pdb")


def test_nef_shifts_peaks_and_sequence(tmp_path):
    p = tmp_path / "x.nef"
    p.write_text(NEF)
    d = io.read_nef(p)
    seq = d.sequences["A"]
    assert (seq.residues, seq.start) == ("GSWQ", -1)
    shifts = d.table[d.table["sample"] == "x_shifts_default"]
    assert shifts["label"].tolist() == ["0.HN", "1.HN", "1.HE1", "2.HE21", "2.HE22"]
    peaks = d.table[d.table["sample"] == "x_hsqc"]
    assert peaks["peak"].tolist() == [1, 2, 3]
    assert peaks["label"].tolist()[:2] == ["0.HN", "1.HE1"] and peaks["label"].isna().tolist()[2]
    assert peaks["intensity"].tolist() == [1000, 900, 500]


def test_load_peaklists_reads_star_and_nef(star_path, tmp_path):
    nef = tmp_path / "x.nef"
    nef.write_text(NEF)
    t = io.load_peaklists([star_path, nef])
    assert set(t["sample"]) == {"prot", "x_shifts_default", "x_hsqc"}


@pytest.mark.skipif(not os.environ.get("NMRTOOLS_ONLINE"), reason="set NMRTOOLS_ONLINE=1")
def test_read_bmrb_online():
    d = io.read_bmrb(36081)
    t = d.table
    assert t.set_index("label").loc["2.HN", ["ppm_h", "ppm_x"]].tolist() == [8.607, 123.656]
    assert d.sequences["1"].residues.startswith("MQIFVKTLTGKT")
