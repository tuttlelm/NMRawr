# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from nmrtools import compare, export
from nmrtools import peaks as pk
from nmrtools.sequence import NumberingError, Sequence, apply_sequence, check_numbering
from tests.conftest import make_peaks


def test_sequence_from_fasta_and_numbering():
    s = Sequence.from_text(">tagged protein\nGS mwr\nKE\n>second\nAAAA\n", start=-1)
    assert s.residues == "GSMWRKE"
    assert (s.start, s.end) == (-1, 5)
    assert [s.resname(r) for r in (-1, 0, 1, 2, 5, 6)] == ["G", "S", "M", "W", "E", None]
    assert list(s.numbers()) == list(range(-1, 6))


def test_sequence_rejects_unknown_codes():
    with pytest.raises(ValueError, match="unknown residue codes"):
        Sequence("MJW")


def test_apply_sequence_resolves_side_chains(caplog):
    seq = Sequence("GSWRNQ", start=0)  # G0 S1 W2 R3 N4 Q5
    t = make_peaks(
        "a",
        [("1.hn", 8.0, 120.0), ("2.e", 10.1, 129.0), ("3.e", 7.2, 85.0),
         ("4.HN21", 7.5, 112.0), ("5.HN21", 6.9, 111.0), ("9.hn", 8.2, 121.0)],
    )  # fmt: skip
    assert t["label"].tolist()[1:3] == ["2.E", "3.E"]
    with caplog.at_level("WARNING"):
        out = apply_sequence(t, seq)
    assert out["resname"].tolist() == ["S", "W", "R", "N", "Q", None]
    assert out["label"].tolist() == ["1.HN", "2.HE1", "3.HE", "4.HD21", "5.HE21", "9.HN"]
    assert "a: 1 labelled residues outside the sequence (0 to 5): 9" in caplog.text


def test_label_residue_name_kept_unless_prefer_sequence(caplog):
    t = make_peaks("a", [("F2.hn", 8.0, 120.0)])
    with caplog.at_level("WARNING"):
        out = apply_sequence(t, Sequence("GSW", start=0))
    assert out["resname"].tolist() == ["F"]
    assert "residue names differ" in caplog.text and "F2 (sequence W)" in caplog.text
    out = apply_sequence(t, Sequence("GSW", start=0), prefer_sequence=True)
    assert out["resname"].tolist() == ["W"]


# 50 residues, prolines spread unevenly, tryptophans at 7 and 29
SEQ = "MSPKTLWEPRDGPAQYVNPLFEKHPTGSWIPQDRELPAKSMPGVTYEPNA"


def _assigned_list(peaklist, shift=0):
    """HN labels for every non-proline residue after the first, HE1 for each Trp; residue
    numbers shifted by ``shift`` (as in a list numbered differently from the sequence)."""
    rows = []
    for i, res in enumerate(SEQ[1:], start=2):
        if res != "P":
            rows.append((f"{i + shift}.hn", 8.0 + 0.01 * i, 120.0))
        if res == "W":
            rows.append((f"{i + shift}.he1", 10.1, 129.0))
    return make_peaks(peaklist, rows)


def test_check_numbering_finds_offset():
    seq = Sequence(SEQ)
    good = check_numbering(_assigned_list("a"), seq)["a"]
    assert good.ok and good.conflicts == 0 and good.best_offsets[0] == 0
    bad = check_numbering(_assigned_list("b", shift=20), seq)["b"]
    assert not bad.ok and bad.hn_on_pro and bad.best_conflicts == 0
    assert bad.best_offsets == [-20] and bad.n_best == 1
    assert "offset -20 gives 0" in bad.summary()


def test_apply_sequence_refuses_misnumbered_list():
    seq = Sequence(SEQ)
    t = pk.concat([_assigned_list("good"), _assigned_list("shifted", shift=20)])
    with pytest.raises(NumberingError, match=r"shifted: .*offset -20 gives 0"):
        apply_sequence(t, seq)
    apply_sequence(t, seq, force=True)  # allowed on request
    fixed = pk.renumber(t, offset=-20, peaklists=["shifted"])
    out = apply_sequence(fixed, seq)
    w = out[out["atom"] == "HE1"]
    assert set(w["resname"]) == {"W"} and len(w) == 4


def test_labelling_error_only_warns(caplog):
    t = _assigned_list("a")
    t = pk.concat([t, make_peaks("a", [("3.hn", 8.3, 118.0)])])  # residue 3 is a proline
    with caplog.at_level("WARNING"):
        apply_sequence(t, Sequence(SEQ))
    assert "1 HN labels on Pro (3)" in caplog.text


def test_all_labels_outside_is_refused():
    t = _assigned_list("far", shift=1000)
    check = check_numbering(t, Sequence(SEQ))["far"]
    assert check.all_outside and not check.ok and check.best_offsets == [-1000]
    with pytest.raises(NumberingError, match="outside the sequence"):
        apply_sequence(t, Sequence(SEQ))


def test_apply_sequence_to_some_peaklists():
    t = pk.concat(
        [make_peaks("a", [("2.e", 10.1, 129.0)]), make_peaks("b", [("2.e", 10.1, 129.0)])]
    )
    out = apply_sequence(t, Sequence("GSW", start=0), peaklists=["a"])
    assert out["label"].tolist() == ["2.HE1", "2.E"]


def test_renumber_offset_mapping_and_peaklists():
    t = pk.concat(
        [
            make_peaks("a", [("W3.hn", 8.0, 120.0), ("5.he1", 10.0, 129.0), ("", 7.0, 110.0)]),
            make_peaks("b", [("3.hn", 8.0, 120.0)]),
        ]
    )
    out = pk.renumber(t, offset=-4, peaklists=["a"])
    assert out["resid"].tolist()[:2] == [-1, 1]
    assert out["label"].tolist() == ["-1.HN", "1.HE1", None, "3.HN"]
    assert out["label_h_raw"].tolist() == ["W-1.hn", "1.he1", "", "3.hn"]
    assert out["resname"].tolist()[0] == "W"
    # the renumbered raw labels parse back to the same numbers
    assert [pk.parse_label(x)[0] for x in out["label_h_raw"]] == [-1, 1, None, 3]
    m = pk.renumber(t, mapping={3: 0}, offset=100)
    assert m["resid"].fillna(-999).tolist() == [0, 105, -999, 0]
    f = pk.renumber(t, mapping=lambda r: -r)
    assert f["resid"].fillna(-999).tolist() == [-3, -5, -999, -3]


def test_negative_and_zero_numbers_through_analysis(tmp_path):
    t = pk.concat(
        [
            make_peaks("a", [("-2.hn", 8.0, 120.0), ("0.hn", 8.5, 115.0)]),
            make_peaks("b", [("-2.hn", 8.01, 120.1), ("0.hn", 8.51, 115.1)]),
        ]
    )
    c = compare.assigned_csp(t, "a")
    assert c["resid"].tolist() == [-2, 0]
    p = tmp_path / "v.pml"
    export.write_pymol_script(dict(zip(c["resid"], c["csp"], strict=True)), p, "prot")
    assert "and resi \\-2 and name CA, b=" in p.read_text()
    assert "and resi 0 and name CA, b=" in p.read_text()


def test_states_share_residue_type():
    t = make_peaks("a", [("2.e", 10.1, 129.0), ("2b.e", 10.2, 129.5)])
    out = apply_sequence(t, Sequence("GSW", start=0))
    assert out["resname"].tolist() == ["W", "W"]
    assert out["label"].tolist() == ["2.HE1", "2b.HE1"]
