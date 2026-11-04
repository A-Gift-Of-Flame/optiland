"""PrescriptionDiff — compare two optical systems side by side.

Kramer Harrison, 2026
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import zip_longest
from typing import TYPE_CHECKING

from optiland.prescription.document import (
    Document,
    KeyValueBlock,
    Section,
    TableBlock,
    TextBlock,
)
from optiland.prescription.prescription import Prescription

if TYPE_CHECKING:
    import os
    from collections.abc import Iterator

    from optiland.optic.optic import Optic
    from optiland.prescription.document import Block
    from optiland.prescription.renderers.base import BaseRenderer
    from optiland.prescription.sections.base import BaseSection

_ABSENT = "(absent)"


@dataclass(frozen=True)
class Change:
    """One difference between two prescriptions.

    Attributes:
        section: Title of the section containing the difference.
        block_title: Title of the block containing the difference, if any.
        row: Row label: the key of a key-value row, or the first column and
            value of a table row (for example ``"S# 2"``).
        column: Column header for table cells, ``"Value"`` for key-value rows.
            ``"(row)"`` marks a table row present on only one side,
            ``"(block)"`` a block present on only one side.
        value_a: Formatted value in the first optic, or ``"(absent)"``.
        value_b: Formatted value in the second optic, or ``"(absent)"``.
    """

    section: str
    block_title: str | None
    row: str
    column: str
    value_a: str
    value_b: str


def _row_label(headers: list[str], row: list[str], position: int) -> str:
    if headers and row:
        return f"{headers[0]} {row[0]}"
    return f"Row {position + 1}"


def _describe(block: Block | None) -> str:
    if block is None:
        return _ABSENT
    if isinstance(block, TextBlock):
        return block.text
    return getattr(block, "title", None) or type(block).__name__


def _key_value_changes(
    section: str, a: KeyValueBlock, b: KeyValueBlock
) -> Iterator[Change]:
    rows_a, rows_b = dict(a.rows), dict(b.rows)
    for key in [*rows_a, *(k for k in rows_b if k not in rows_a)]:
        value_a, value_b = rows_a.get(key, _ABSENT), rows_b.get(key, _ABSENT)
        if value_a != value_b:
            yield Change(section, a.title or b.title, key, "Value", value_a, value_b)


def _table_changes(section: str, a: TableBlock, b: TableBlock) -> Iterator[Change]:
    title = a.title or b.title
    for pos, (row_a, row_b) in enumerate(zip_longest(a.rows, b.rows)):
        if row_a is None or row_b is None:
            present = row_a if row_a is not None else row_b
            label = _row_label(a.headers or b.headers, present, pos)
            text = " | ".join(present)
            yield Change(
                section,
                title,
                label,
                "(row)",
                text if row_a is not None else _ABSENT,
                text if row_b is not None else _ABSENT,
            )
            continue
        cells_a = dict(zip(a.headers, row_a, strict=False))
        cells_b = dict(zip(b.headers, row_b, strict=False))
        label = _row_label(a.headers, row_a, pos)
        for column in [*cells_a, *(c for c in cells_b if c not in cells_a)]:
            value_a = cells_a.get(column, _ABSENT)
            value_b = cells_b.get(column, _ABSENT)
            if value_a != value_b:
                yield Change(section, title, label, column, value_a, value_b)


def _block_changes(section: str, a: Block | None, b: Block | None) -> Iterator[Change]:
    if a is None or b is None or type(a) is not type(b):
        present = a if a is not None else b
        yield Change(
            section,
            None,
            "(block)",
            type(present).__name__,
            _describe(a),
            _describe(b),
        )
    elif isinstance(a, KeyValueBlock) and isinstance(b, KeyValueBlock):
        yield from _key_value_changes(section, a, b)
    elif isinstance(a, TableBlock) and isinstance(b, TableBlock):
        yield from _table_changes(section, a, b)
    elif isinstance(a, TextBlock) and isinstance(b, TextBlock) and a.text != b.text:
        yield Change(section, None, "(text)", "Text", a.text, b.text)


class PrescriptionDiff:
    """Compares the prescriptions of two optical systems.

    Both optics are described with the same sections (see
    :class:`~optiland.prescription.Prescription`) and compared section by
    section and block by block:

    * ``KeyValueBlock`` rows are matched by key.
    * ``TableBlock`` rows are matched by position (for the surface tables,
      the surface index). Extra rows on either side are reported as added or
      removed, using ``"(absent)"`` for the missing side.
    * ``TextBlock`` blocks are matched by position and compared as text.

    Values are compared as the formatted strings the sections produce, so a
    change means "different at displayed precision". There is no numeric
    tolerance: two values that print identically are never reported.

    Args:
        optic_a: The first optical system (typically the reference).
        optic_b: The second optical system (typically the modified one).
        sections: Optional list of section instances used for both optics.
            Defaults to the same set as :class:`~optiland.prescription.Prescription`.
        labels: Names of the two optics, used as column headers.

    Raises:
        NotImplementedError: If either optic is a MultiConfiguration object.
    """

    def __init__(
        self,
        optic_a: Optic,
        optic_b: Optic,
        sections: list[BaseSection] | None = None,
        labels: tuple[str, str] = ("A", "B"),
    ) -> None:
        from optiland.multiconfig import MultiConfiguration

        if isinstance(optic_a, MultiConfiguration) or isinstance(
            optic_b, MultiConfiguration
        ):
            raise NotImplementedError(
                "PrescriptionDiff does not support MultiConfiguration objects. "
                "Pass single Optic instances.  Access individual configs via "
                "multi_config.configs[i] and compare them pairwise."
            )
        self._prescription_a = Prescription(optic_a, sections)
        self._prescription_b = Prescription(optic_b, sections)
        self._labels = labels

    def _compare(self) -> list[tuple[str, list[Change]]]:
        """Return ``(section title, changes)`` for every compared section."""
        doc_a = self._prescription_a.build()
        doc_b = self._prescription_b.build()
        result = []
        for sec_a, sec_b in zip(doc_a.sections, doc_b.sections, strict=True):
            changes = [
                change
                for blk_a, blk_b in zip_longest(sec_a.blocks, sec_b.blocks)
                for change in _block_changes(sec_a.title, blk_a, blk_b)
            ]
            result.append((sec_a.title, changes))
        return result

    def changes(self) -> list[Change]:
        """Return every difference between the two optics.

        Returns:
            List of :class:`Change`, in section and block order. Empty when
            the two prescriptions are identical at displayed precision.
        """
        return [c for _, changes in self._compare() for c in changes]

    def build(self) -> Document:
        """Build and return the diff Document without rendering.

        Returns:
            Document with a summary section (number of changes per section,
            ``"no changes"`` for unchanged sections) followed by one section
            per input section that has changes, each holding a table with
            the columns ``Row``, ``Column`` and the two labels.
        """
        label_a, label_b = self._labels
        compared = self._compare()
        summary = KeyValueBlock(
            rows=[
                (title, f"{len(c)} {'change' if len(c) == 1 else 'changes'}")
                if c
                else (title, "no changes")
                for title, c in compared
            ]
        )
        sections = [Section(title="Summary", blocks=[summary])]
        for title, changes in compared:
            if not changes:
                continue
            rows = [
                [
                    f"{c.block_title}: {c.row}" if c.block_title else c.row,
                    c.column,
                    c.value_a,
                    c.value_b,
                ]
                for c in changes
            ]
            table = TableBlock(headers=["Row", "Column", label_a, label_b], rows=rows)
            sections.append(Section(title=title, blocks=[table]))
        return Document(
            title=f"Prescription Diff — {label_a} vs {label_b}",
            generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            sections=sections,
        )

    def view(self) -> None:
        """Print the diff to the console using ConsoleRenderer."""
        from optiland.prescription.renderers.console import ConsoleRenderer

        ConsoleRenderer().print(self.build())

    def save(
        self,
        path: str | os.PathLike,
        renderer: BaseRenderer | None = None,
    ) -> None:
        """Save the diff to a file.

        Args:
            path: Output file path.  Extension determines the renderer
                when renderer is None: ``.pdf`` → PDFRenderer, anything
                else → PlainTextRenderer.
            renderer: Explicit renderer instance.  Overrides extension
                inference.
        """
        path = pathlib.Path(path)
        if renderer is None:
            if path.suffix.lower() == ".pdf":
                from optiland.prescription.renderers.pdf import PDFRenderer

                renderer = PDFRenderer()
            else:
                from optiland.prescription.renderers.plain_text import (
                    PlainTextRenderer,
                )

                renderer = PlainTextRenderer()
        renderer.write(self.build(), path)
