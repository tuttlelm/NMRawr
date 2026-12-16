# SPDX-License-Identifier: GPL-3.0-or-later
"""The crosshair fields in a Spectra window's status bar (docs/GUI.md, "Crosshairs"): each
crosshair's position in a box in its colour, where a shift can be typed to move it there; the
distance between them in Hz; the intensity at each and their ratio."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from nmrtools.gui.model import CROSSHAIRS, Axis, axis_name

__all__ = ["CROSSHAIR_COLORS", "CrosshairBar", "PositionField"]

CROSSHAIR_COLORS = {"black": "#000000", "red": "#d62728"}
VALUE_COLOR = "#1f3fbf"  # the differences and the ratio: neither crosshair's
PPM_DECIMALS = 4


class PositionField(QtWidgets.QLineEdit):
    """One crosshair's shift on one axis, in the crosshair's colour. Enter (or leaving the box)
    after typing moves the crosshair there; Esc puts back the shown value."""

    def __init__(self, color: str, axis: str, place: Callable[[str, str, float], None]) -> None:
        super().__init__()
        self.color, self.axis, self._place = color, axis, place
        self._shown = ""
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.setStyleSheet(f"QLineEdit {{ color: {CROSSHAIR_COLORS[color]}; }}")
        validator = QtGui.QDoubleValidator(self)
        validator.setNotation(QtGui.QDoubleValidator.Notation.StandardNotation)
        validator.setLocale(QtCore.QLocale.c())  # a point, whatever the desktop's language
        self.setValidator(validator)
        self.setFixedWidth(self.fontMetrics().horizontalAdvance("-000.00000") + 12)
        self.editingFinished.connect(self._typed)

    def show_value(self, value: float | None) -> None:
        """Show ``value`` unless a shift is being typed here."""
        self._shown = "" if value is None else f"{value:.{PPM_DECIMALS}f}"
        if not self.hasFocus() or not self.isModified():
            self.setText(self._shown)
            self.setModified(False)

    def _typed(self) -> None:
        text = self.text().strip()
        if not self.isModified() or text == self._shown:
            return
        self.setModified(False)
        try:
            value = float(text)
        except ValueError:
            self.setText(self._shown)
            return
        self._place(self.color, self.axis, value)

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if ev.key() == QtCore.Qt.Key.Key_Escape:
            self.setText(self._shown)
            self.setModified(False)
            self.clearFocus()
            ev.accept()
            return
        super().keyPressEvent(ev)


class CrosshairBar(QtWidgets.QWidget):
    """Black x, y and red x, y (typed in to move the crosshairs), Δx and Δy in Hz (red minus
    black, with each axis' spectrometer frequency; ppm in the tooltip), and the intensity at
    each crosshair and red/black."""

    def __init__(self, place: Callable[[str, str, float], None]) -> None:
        super().__init__()
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(2)
        self.fields: dict[tuple[str, str], PositionField] = {}
        for c in CROSSHAIRS:
            for a in ("x", "y"):
                f = PositionField(c, a, place)
                self.fields[c, a] = f
                layout.addWidget(f)
            layout.addSpacing(8)
        self.delta: dict[str, QtWidgets.QLabel] = {}
        for a in ("x", "y"):
            layout.addWidget(QtWidgets.QLabel(f"<b>Δ{a.upper()} (Hz)</b>"))
            self.delta[a] = self._value_label(VALUE_COLOR, "-0000.00")
            layout.addWidget(self.delta[a])
            layout.addSpacing(8)
        int_name = QtWidgets.QLabel("<b>Int.</b>")
        layout.addWidget(int_name)
        self.intensity = {c: self._value_label(CROSSHAIR_COLORS[c], "-0.000e+00")
                          for c in CROSSHAIRS}  # fmt: skip
        for c in CROSSHAIRS:
            layout.addWidget(self.intensity[c])
        ratio_name = QtWidgets.QLabel("<b>red/black</b>")
        ratio_name.setContentsMargins(6, 0, 0, 0)
        layout.addWidget(ratio_name)
        self.ratio = self._value_label(VALUE_COLOR, "-0.000")
        layout.addWidget(self.ratio)
        layout.addStretch(1)
        # in a narrow window the ratio goes first, then the intensities; the positions and
        # differences stay
        self._optional = [[int_name, *self.intensity.values()], [ratio_name, self.ratio]]
        self._steps: list[int] | None = None

    def _widths(self) -> list[int]:
        """The bar's least width with none, the first, and every optional group shown."""
        if self._steps is None:
            layout, steps = self.layout(), []
            for n in range(len(self._optional) + 1):
                self._show_groups(n)
                layout.invalidate()
                steps.append(layout.minimumSize().width())
            self._steps = steps
        return self._steps

    def _show_groups(self, n: int) -> None:
        for i, group in enumerate(self._optional):
            for w in group:
                w.setVisible(i < n)

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802
        return QtCore.QSize(self._widths()[0], super().minimumSizeHint().height())

    def resizeEvent(self, ev) -> None:  # noqa: N802
        steps = self._widths()
        self._show_groups(max(n for n, w in enumerate(steps) if n == 0 or w <= ev.size().width()))
        super().resizeEvent(ev)

    def changeEvent(self, ev) -> None:  # noqa: N802
        if ev.type() in (QtCore.QEvent.Type.FontChange, QtCore.QEvent.Type.StyleChange):
            self._steps = None
        super().changeEvent(ev)

    @staticmethod
    def _value_label(color: str, widest: str) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel()
        label.setStyleSheet(f"color: {color};")
        label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                           | QtCore.Qt.AlignmentFlag.AlignVCenter)  # fmt: skip
        label.setMinimumWidth(label.fontMetrics().horizontalAdvance(widest))
        label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        return label

    def show_state(
        self,
        positions: dict[str, tuple[float | None, float | None]],
        axes: tuple[Axis, Axis] | None,
        values: dict[str, float] | None = None,
        source: str = "",
    ) -> None:
        """Show the crosshairs at ``positions`` (colour: (x, y) in ppm) along ``axes`` (their
        spectrometer frequencies give Hz), and ``values``, the intensities at each crosshair in
        dataset ``source``."""
        for (c, a), f in self.fields.items():
            f.show_value(positions.get(c, (None, None))[0 if a == "x" else 1])
            if axes is not None:
                ax = axes[0 if a == "x" else 1]
                f.setToolTip(f"{c} crosshair, {axis_name(ax)} (ppm): type a shift and press "
                             "Enter to move it there")  # fmt: skip
        for i, a in enumerate(("x", "y")):
            b, r = positions.get("black", (None, None))[i], positions.get("red", (None, None))[i]
            label = self.delta[a]
            if axes is None or b is None or r is None:
                label.setText("")
                label.setToolTip("")
                continue
            d, sf = r - b, axes[i].sf
            label.setText(f"{d * sf:+.2f}" if sf else "")
            label.setToolTip(f"red - black, {axis_name(axes[i])}: {d:+.{PPM_DECIMALS}f} ppm"
                             + (f" ({sf:.3f} MHz)" if sf else " (no spectrometer frequency)"))
        values = values or {}
        for c, label in self.intensity.items():
            v = values.get(c)
            ok = v is not None and np.isfinite(v)
            label.setText(f"{v:.4g}" if ok else "")
            label.setToolTip(f"intensity at the {c} crosshair in {source}" if ok and source
                             else "")  # fmt: skip
        vb, vr = values.get("black"), values.get("red")
        ok = vb is not None and vr is not None and bool(vb) and np.isfinite(vb) \
            and np.isfinite(vr)  # fmt: skip
        self.ratio.setText(f"{vr / vb:.3g}" if ok else "")

    def text(self) -> str:
        """The bar as one line (for tests and the log)."""
        parts = [" ".join(self.fields[c, a].text() or "-" for a in ("x", "y")) for c in CROSSHAIRS]
        parts += [f"Δ{a} {self.delta[a].text() or '-'} Hz" for a in ("x", "y")]
        parts.append("Int. " + " ".join(self.intensity[c].text() or "-" for c in CROSSHAIRS))
        parts.append(f"red/black {self.ratio.text() or '-'}")
        return "  ".join(parts)
