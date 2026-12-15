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
    assert set(t["peaklist"]) == {"prot"}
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
    shifts = d.table[d.table["peaklist"] == "x_shifts_default"]
    assert shifts["label"].tolist() == ["0.HN", "1.HN", "1.HE1", "2.HE21", "2.HE22"]
    peaks = d.table[d.table["peaklist"] == "x_hsqc"]
    assert peaks["peak"].tolist() == [1, 2, 3]
    assert peaks["label"].tolist()[:2] == ["0.HN", "1.HE1"] and peaks["label"].isna().tolist()[2]
    assert peaks["intensity"].tolist() == [1000, 900, 500]


def test_load_peaklists_reads_star_and_nef(star_path, tmp_path):
    nef = tmp_path / "x.nef"
    nef.write_text(NEF)
    t = io.load_peaklists([star_path, nef])
    assert set(t["peaklist"]) == {"prot", "x_shifts_default", "x_hsqc"}


@pytest.mark.skipif(not os.environ.get("NMRTOOLS_ONLINE"), reason="set NMRTOOLS_ONLINE=1")
def test_read_bmrb_online():
    d = io.read_bmrb(36081)
    t = d.table
    assert t.set_index("label").loc["2.HN", ["ppm_h", "ppm_x"]].tolist() == [8.607, 123.656]
    assert d.sequences["1"].residues.startswith("MQIFVKTLTGKT")


# NMR-STAR 2.1, as NMRViewJ wrote it: sequence numbered from 1 with author numbers from 277,
# shifts with author numbers, and a 2D peak list (proton dimension named "HN")
STAR21 = """data_test21
save_prot
_Saveframe_category    monomeric_polymer
_Mol_residue_sequence    @
loop_
   _Residue_seq_code
   _Residue_author_seq_code
   _Residue_label
   1 277 ASN
   2 278 TRP
   3 279 PRO
stop_
save_
save_assignments_prot
_Saveframe_category    assigned_chemical_shifts
loop_
  _Atom_shift_assign_ID
  _Residue_seq_code
  _Residue_label
  _Atom_name
  _Atom_type
  _Chem_shift_value
0 277 ASN HN H 8.464
1 277 ASN N N 120.275
2 278 TRP HN H 8.10
3 278 TRP N N 121.0
4 278 TRP HE1 H 10.1
5 278 TRP NE1 N 129.2
6 279 PRO CA C 63.591
stop_
save_
save_spectral_peak_list_hsqc
_Saveframe_category    spectral_peak_list
_Text_data    '  @   '
loop_
      _Peaklist_label
      _Peaklist_dim
'HN' 0
'N' 1
stop_
loop_
      _Peak_list_number
      _Intensity_height
      _Intensity_volume
      _Peak_status
      _comment
      _Dim_1_label
      _Dim_1_chem_shift
      _Dim_2_label
      _Dim_2_chem_shift

0 9.0682 92.1 0 ""
"277.hn" 8.46347
"277.n" 120.27
1 23.40 635.5 0 "a note"
"" 8.76095
"" 125.76214
stop_
save_
"""

BARE_LOOP = """loop_
  _Atom_shift_assign_ID
  _Residue_seq_code
  _Residue_label
  _Atom_name
  _Chem_shift_value
1 5 GLY HN 8.3
2 5 GLY N 109.0
3 6 SER HN 8.1
stop_
"""

# NMRViewJ version 3 save: no data_ line, peaks labelled through resonances
NVJ_V3 = """save_entity_1
   _Entity.Sf_category   entity
   _Entity.Sf_framecode  entity_1
   _Entity.ID            1
   _Entity.Polymer_type  polypeptide(L)
   loop_
      _Entity_comp_index.ID
      _Entity_comp_index.Auth_seq_ID
      _Entity_comp_index.Comp_ID
      _Entity_comp_index.Entity_ID
      1 76 GLY 1
      2 77 SER 1
   stop_
save_

save_my-hsqc
   _Spectral_peak_list.Sf_category   spectral_peak_list
   _Spectral_peak_list.Sf_framecode  my-hsqc
   _Spectral_peak_list.ID            1
   loop_
      _Spectral_dim.ID
      _Spectral_dim.Atom_type
      1 H
      2 N
   stop_
   loop_
      _Peak.ID
      _Peak.Status
      0 0
      1 0
   stop_
   loop_
      _Peak_general_char.Peak_ID
      _Peak_general_char.Intensity_val
      _Peak_general_char.Measurement_method
      0 0.13 height
      0 2.5  volume
      1 8.09 height
   stop_
   loop_
      _Peak_char.Peak_ID
      _Peak_char.Spectral_dim_ID
      _Peak_char.Chem_shift_val
      _Peak_char.Line_width_val
      0 1 8.47 20.5
      0 2 118.6 15.2
      1 1 7.40 19.0
      1 2 110.1 14.0
   stop_
   loop_
      _Assigned_peak_chem_shift.Peak_ID
      _Assigned_peak_chem_shift.Spectral_dim_ID
      _Assigned_peak_chem_shift.Resonance_ID
      0 1 0
      0 2 1
   stop_
save_

save_resonance_linker_list
   _Resonance_linker_list.Sf_category   resonance_linker
   _Resonance_linker_list.Sf_framecode  resonance_linker_list
   loop_
      _Resonance.ID
      _Resonance.Name
      0 77.HN
      1 77.N
   stop_
save_
"""


def test_nmrstar_21(tmp_path):
    p = tmp_path / "old.str"
    p.write_text(STAR21)
    d = io.read_nmrstar(p)
    shifts = d.table[d.table["peaklist"] == "old"]
    assert shifts["label"].tolist() == ["277.HN", "278.HN", "278.HE1"]
    seq = d.sequences["prot"]
    assert (seq.residues, seq.start) == ("NWP", 277)
    peaks = d.table[d.table["peaklist"] == "hsqc"]
    assert peaks["label"].tolist()[0] == "277.HN" and peaks["label"].isna().tolist()[1]
    assert peaks["ppm_x"].tolist() == [120.27, 125.76214]
    assert peaks["intensity"].tolist() == [9.0682, 23.40]
    assert peaks["comment"].tolist() == ["", "a note"]


def test_bare_star_loop(tmp_path):
    p = tmp_path / "bare.str"
    p.write_text(BARE_LOOP)
    d = io.read_nmrstar(p)
    assert d.table["label"].tolist() == ["5.HN"] and d.sequences == {}


def test_nmrview_v3_save_without_data_line(tmp_path):
    p = tmp_path / "proj.str"
    p.write_text(NVJ_V3)
    d = io.read_nmrstar(p)
    t = d.table
    assert set(t["peaklist"]) == {"my-hsqc"}
    assert t["label"].tolist()[0] == "77.HN" and t["label"].isna().tolist()[1]
    assert t["intensity"].tolist() == [0.13, 8.09] and t["volume"].tolist()[0] == 2.5
    assert t["width_h"].tolist() == [20.5, 19.0]
    assert (d.sequences["1"].residues, d.sequences["1"].start) == ("GS", 76)


def test_parse_star_quotes_and_text_fields():
    from nmrtools.io.star21 import parse_star

    frames = parse_star(
        "data_x\n_tag1 'it''s quoted'\n_tag2\n;\nmulti\nline\n;\n_tag3 \"a b\"\n"
        "loop_\n_a\n_b\n1 'x y'\n2 \"\" # comment\nstop_\n"
    )
    top = frames[0]
    assert top.tags["_tag2"] == "multi\nline" and top.tags["_tag3"] == "a b"
    assert top.loops[0].rows == [["1", "x y"], ["2", ""]]
