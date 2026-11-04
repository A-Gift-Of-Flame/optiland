"""Tests for PrescriptionDiff."""

from __future__ import annotations

import copy
import dataclasses

import pytest

from optiland.materials import Material
from optiland.multiconfig import MultiConfiguration
from optiland.prescription import (
    BaseSection,
    Change,
    FirstOrderSection,
    PrescriptionDiff,
    SurfaceGeometryTableSection,
    SurfaceMaterialTableSection,
)
from optiland.prescription.document import (
    Document,
    KeyValueBlock,
    Section,
    SeparatorBlock,
    TableBlock,
    TextBlock,
)


def _tables_only():
    return [SurfaceGeometryTableSection(), SurfaceMaterialTableSection()]


@pytest.fixture
def modified(cooke_triplet):
    """Copy of the triplet with one radius, one thickness and one glass changed."""
    lens = copy.deepcopy(cooke_triplet)
    lens.updater.set_radius(30.0, 1)
    lens.updater.set_thickness(5.0, 2)
    lens.updater.set_material(Material("SF1", "schott"), 3)
    return lens


class _StubSection(BaseSection):
    """Section whose content is taken from ``optic.stub_blocks``."""

    def build(self, optic):
        return Section(title="Stub", blocks=copy.deepcopy(optic.stub_blocks))


class _StubOptic:
    def __init__(self, *blocks):
        self.name = "stub"
        self.stub_blocks = list(blocks)


def _stub_changes(blocks_a, blocks_b):
    diff = PrescriptionDiff(
        _StubOptic(*blocks_a), _StubOptic(*blocks_b), sections=[_StubSection()]
    )
    return diff.changes()


class TestChanges:
    def test_identical_optics_have_no_changes(self, cooke_triplet):
        assert (
            PrescriptionDiff(cooke_triplet, copy.deepcopy(cooke_triplet)).changes()
            == []
        )

    def test_same_object_has_no_changes(self, cooke_triplet):
        assert PrescriptionDiff(cooke_triplet, cooke_triplet).changes() == []

    def test_radius_thickness_glass(self, cooke_triplet, modified):
        changes = PrescriptionDiff(
            cooke_triplet, modified, sections=_tables_only()
        ).changes()
        found = {(c.row, c.column): (c.value_a, c.value_b) for c in changes}
        assert found == {
            ("S# 1", "Radius (mm)"): ("22.0136", "30.0000"),
            ("S# 2", "Thickness (mm)"): ("6.0076", "5.0000"),
            # A glass change shows up as name, index and Abbe number.
            ("S# 3", "Material"): ("F2", "SF1"),
            ("S# 3", "nd"): ("1.6200", "1.7174"),
            ("S# 3", "Vd"): ("36.3665", "29.5128"),
        }
        assert len(changes) == len(found)

    def test_default_sections_include_first_order(self, cooke_triplet, modified):
        changes = PrescriptionDiff(cooke_triplet, modified).changes()
        first_order = {c.row for c in changes if c.section == "First-Order Properties"}
        assert "Effective Focal Length (EFL)" in first_order
        assert {c.section for c in changes} >= {
            "First-Order Properties",
            "Surface Data — Geometry",
            "Surface Data — Materials",
            "Seidel Aberration Coefficients",
        }

    def test_change_values_follow_argument_order(self, cooke_triplet, modified):
        forward = PrescriptionDiff(cooke_triplet, modified, _tables_only()).changes()
        backward = PrescriptionDiff(modified, cooke_triplet, _tables_only()).changes()
        assert [(c.value_b, c.value_a) for c in backward] == [
            (c.value_a, c.value_b) for c in forward
        ]

    def test_change_is_frozen(self):
        change = Change("s", None, "r", "c", "a", "b")
        with pytest.raises(dataclasses.FrozenInstanceError):
            change.row = "x"

    def test_difference_below_display_precision_is_ignored(self, cooke_triplet):
        lens = copy.deepcopy(cooke_triplet)
        lens.updater.set_thickness(6.0076 + 1e-7, 2)
        assert PrescriptionDiff(cooke_triplet, lens, _tables_only()).changes() == []

    def test_removed_surface_reports_missing_row(self, cooke_triplet):
        shorter = copy.deepcopy(cooke_triplet)
        shorter.surfaces.remove(6)
        changes = PrescriptionDiff(cooke_triplet, shorter, _tables_only()).changes()
        rows = [c for c in changes if c.column == "(row)"]
        assert [(c.section, c.row, c.value_b) for c in rows] == [
            ("Surface Data — Geometry", "S# 7", "(absent)"),
            ("Surface Data — Materials", "S# 7", "(absent)"),
        ]
        assert all(c.value_a.startswith("7 | ") for c in rows)

    def test_added_surface_reports_missing_row(self, cooke_triplet):
        shorter = copy.deepcopy(cooke_triplet)
        shorter.surfaces.remove(6)
        changes = PrescriptionDiff(shorter, cooke_triplet, _tables_only()).changes()
        rows = [c for c in changes if c.column == "(row)"]
        assert len(rows) == 2
        assert all(c.value_a == "(absent)" for c in rows)

    def test_different_surface_count_does_not_crash_default_sections(
        self, cooke_triplet
    ):
        shorter = copy.deepcopy(cooke_triplet)
        shorter.surfaces.remove(6)
        assert PrescriptionDiff(cooke_triplet, shorter).changes()


class TestBlockMatching:
    def test_key_value_rows_matched_by_key(self):
        a = KeyValueBlock(rows=[("x", "1"), ("y", "2")], title="kv")
        b = KeyValueBlock(rows=[("y", "3"), ("z", "4")], title="kv")
        assert _stub_changes([a], [b]) == [
            Change("Stub", "kv", "x", "Value", "1", "(absent)"),
            Change("Stub", "kv", "y", "Value", "2", "3"),
            Change("Stub", "kv", "z", "Value", "(absent)", "4"),
        ]

    def test_key_order_does_not_matter(self):
        a = KeyValueBlock(rows=[("x", "1"), ("y", "2")])
        b = KeyValueBlock(rows=[("y", "2"), ("x", "1")])
        assert _stub_changes([a], [b]) == []

    def test_table_rows_matched_by_position(self):
        headers = ["#", "Name"]
        a = TableBlock(headers=headers, rows=[["1", "a"], ["2", "b"]], title="t")
        b = TableBlock(headers=headers, rows=[["1", "b"], ["2", "a"]], title="t")
        assert _stub_changes([a], [b]) == [
            Change("Stub", "t", "# 1", "Name", "a", "b"),
            Change("Stub", "t", "# 2", "Name", "b", "a"),
        ]

    def test_extra_table_rows_on_either_side(self):
        headers = ["#", "Name"]
        short = TableBlock(headers=headers, rows=[["1", "a"]])
        long = TableBlock(headers=headers, rows=[["1", "a"], ["2", "b"]])
        assert _stub_changes([short], [long]) == [
            Change("Stub", None, "# 2", "(row)", "(absent)", "2 | b")
        ]
        assert _stub_changes([long], [short]) == [
            Change("Stub", None, "# 2", "(row)", "2 | b", "(absent)")
        ]

    def test_text_blocks(self):
        assert _stub_changes([TextBlock("one")], [TextBlock("one")]) == []
        assert _stub_changes([TextBlock("one")], [TextBlock("two")]) == [
            Change("Stub", None, "(text)", "Text", "one", "two")
        ]

    def test_separator_blocks_are_ignored(self):
        assert _stub_changes([SeparatorBlock()], [SeparatorBlock()]) == []

    def test_block_present_on_one_side_only(self):
        kv = KeyValueBlock(rows=[("x", "1")], title="extra")
        footnote = TextBlock("note")
        assert _stub_changes([kv], [kv, footnote]) == [
            Change("Stub", None, "(block)", "TextBlock", "(absent)", "note")
        ]
        assert _stub_changes([kv, kv], [kv]) == [
            Change("Stub", None, "(block)", "KeyValueBlock", "extra", "(absent)")
        ]

    def test_block_type_mismatch(self):
        kv = KeyValueBlock(rows=[("x", "1")], title="kv")
        assert _stub_changes([kv], [TextBlock("t")]) == [
            Change("Stub", None, "(block)", "KeyValueBlock", "kv", "t")
        ]


class TestBuild:
    def test_identical_summary_lists_no_changes(self, cooke_triplet):
        doc = PrescriptionDiff(cooke_triplet, cooke_triplet).build()
        assert isinstance(doc, Document)
        assert [s.title for s in doc.sections] == ["Summary"]
        summary = doc.sections[0].blocks[0]
        assert isinstance(summary, KeyValueBlock)
        assert len(summary.rows) == 5
        assert {v for _, v in summary.rows} == {"no changes"}

    def test_sections_with_changes_get_a_table(self, cooke_triplet, modified):
        sections = [FirstOrderSection(), *_tables_only()]
        diff = PrescriptionDiff(
            cooke_triplet, modified, sections, labels=("before", "after")
        )
        doc = diff.build()
        assert doc.title == "Prescription Diff — before vs after"
        summary = dict(doc.sections[0].blocks[0].rows)
        assert summary == {
            "First-Order Properties": "10 changes",
            "Surface Data — Geometry": "2 changes",
            "Surface Data — Materials": "3 changes",
        }
        assert [s.title for s in doc.sections[1:]] == list(summary)
        for section in doc.sections[1:]:
            (table,) = section.blocks
            assert isinstance(table, TableBlock)
            assert table.headers == ["Row", "Column", "before", "after"]
        geometry = doc.sections[2].blocks[0]
        assert geometry.rows == [
            ["S# 1", "Radius (mm)", "22.0136", "30.0000"],
            ["S# 2", "Thickness (mm)", "6.0076", "5.0000"],
        ]

    def test_unchanged_sections_are_omitted_but_summarised(self, cooke_triplet):
        lens = copy.deepcopy(cooke_triplet)
        lens.updater.set_radius(30.0, 1)
        sections = [SurfaceMaterialTableSection(), SurfaceGeometryTableSection()]
        doc = PrescriptionDiff(cooke_triplet, lens, sections).build()
        assert dict(doc.sections[0].blocks[0].rows) == {
            "Surface Data — Materials": "no changes",
            "Surface Data — Geometry": "1 change",
        }
        assert [s.title for s in doc.sections] == [
            "Summary",
            "Surface Data — Geometry",
        ]

    def test_block_title_prefixes_row(self):
        a = KeyValueBlock(rows=[("x", "1")], title="kv")
        b = KeyValueBlock(rows=[("x", "2")], title="kv")
        diff = PrescriptionDiff(_StubOptic(a), _StubOptic(b), sections=[_StubSection()])
        table = diff.build().sections[1].blocks[0]
        assert table.headers == ["Row", "Column", "A", "B"]
        assert table.rows == [["kv: x", "Value", "1", "2"]]

    def test_sections_argument_is_not_mutated(self, cooke_triplet, modified):
        sections = _tables_only()
        PrescriptionDiff(cooke_triplet, modified, sections).build()
        assert len(sections) == 2


class TestOutput:
    def test_save_plain_text(self, cooke_triplet, modified, tmp_path):
        out = tmp_path / "diff.txt"
        PrescriptionDiff(
            cooke_triplet, modified, _tables_only(), labels=("before", "after")
        ).save(out)
        text = out.read_text(encoding="utf-8")
        assert "PRESCRIPTION DIFF — BEFORE VS AFTER" in text
        assert "Radius (mm)" in text
        assert "22.0136" in text
        assert "30.0000" in text

    def test_save_with_explicit_renderer(self, cooke_triplet, modified, tmp_path):
        from optiland.prescription.renderers.plain_text import PlainTextRenderer

        out = tmp_path / "diff.pdf"
        PrescriptionDiff(cooke_triplet, modified, _tables_only()).save(
            out, renderer=PlainTextRenderer()
        )
        assert "Surface Data — Geometry" in out.read_text(encoding="utf-8")

    def test_save_pdf(self, cooke_triplet, modified, tmp_path):
        pytest.importorskip("reportlab")
        out = tmp_path / "diff.pdf"
        PrescriptionDiff(cooke_triplet, modified).save(out)
        assert out.read_bytes()[:4] == b"%PDF"

    def test_view_prints_to_console(self, cooke_triplet, modified, capsys):
        pytest.importorskip("rich")
        PrescriptionDiff(cooke_triplet, modified, _tables_only()).view()
        out = capsys.readouterr().out
        assert "Prescription Diff" in out
        assert "Radius (mm)" in out


class TestMultiConfiguration:
    @pytest.mark.parametrize("position", [0, 1])
    def test_multiconfiguration_raises(self, cooke_triplet, position):
        multi = MultiConfiguration(copy.deepcopy(cooke_triplet))
        pair = [cooke_triplet, cooke_triplet]
        pair[position] = multi
        with pytest.raises(NotImplementedError, match="MultiConfiguration"):
            PrescriptionDiff(*pair)
