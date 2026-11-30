"""Attention prediction in the live window.

The control is off until it is switched on. Switching it on follows the live
aligned window, one prediction a second after 30 seconds are buffered. Load
recording scores a saved session instead and holds that trace until Follow
live is pressed.

The trace is coloured by thirds of the predictions. Blue is the low third and
amber is the high third: those are the confident extremes. Grey is the middle
third, which is the unreliable zone. A dashed line marks the median. Points
on or above that median are the high half of the median split; the counts are
written under the plot.

The bundled weights were trained on simulated data. That sentence stays on
the panel until a checkpoint trained on labelled recordings is the one in use.
"""

from __future__ import annotations

import time

import numpy as np

from sniff_sync.attention.classify import HIGH, LOW, MIDDLE, UNKNOWN, format_scores
from sniff_sync.attention.files import read_metadata, resolve_checkpoint

_COLOUR = {
    LOW: (61, 126, 196),
    MIDDLE: (110, 106, 92),
    HIGH: (224, 160, 69),
    UNKNOWN: (154, 150, 134),
}


def _title(trained_on):
    if trained_on == "recordings":
        return "Attention (trained on labelled recordings)"
    return "Attention (trained on simulated data)"


def make_attention_panel(history=None, session_directory=None):
    """Build the attention panel. ``history`` is the live rolling window, or None."""
    from PySide6 import QtCore, QtGui, QtWidgets
    import pyqtgraph as pg

    panel = QtWidgets.QWidget()
    panel.setObjectName("attention-prediction")
    panel.setAutoFillBackground(True)
    palette = panel.palette()
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#16180f"))
    panel.setPalette(palette)
    layout = QtWidgets.QVBoxLayout(panel)
    layout.setContentsMargins(8, 4, 8, 4)

    checkpoint = resolve_checkpoint(session_directory=session_directory)
    metadata = read_metadata(checkpoint)
    title = QtWidgets.QLabel(_title(metadata.get("trained_on")))
    title.setStyleSheet("color: #f4f0e4; font-size: 16px; font-weight: 600;")
    layout.addWidget(title)

    caveat = QtWidgets.QLabel(str(metadata.get("caveat") or ""))
    caveat.setWordWrap(True)
    caveat.setStyleSheet("color: #e0a045; font-size: 12px;")
    layout.addWidget(caveat)

    controls = QtWidgets.QHBoxLayout()
    predict_box = QtWidgets.QCheckBox("Predict attention")
    predict_box.setStyleSheet("color: #e6e2d4;")
    load_button = QtWidgets.QPushButton("Load recording")
    live_button = QtWidgets.QPushButton("Follow live")
    live_button.setEnabled(False)
    for widget in (predict_box, load_button, live_button):
        controls.addWidget(widget)
    controls.addStretch(1)
    layout.addLayout(controls)

    status = QtWidgets.QLabel("Turn on prediction for the live stream, or load a recording.")
    status.setWordWrap(True)
    status.setStyleSheet("color: #b7c4b0; font-size: 12px;")
    layout.addWidget(status)

    plot = pg.PlotWidget(title="Predicted attention")
    plot.setLabel("left", "attention", units="0 lapse, 1 on task")
    plot.setLabel("bottom", "time")
    plot.showGrid(x=False, y=True, alpha=0.25)
    trace = plot.plot(pen=pg.mkPen("#e6e2d4", width=1))
    points = pg.ScatterPlotItem()
    plot.addItem(points)
    median_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#f4f0e4", width=1, style=QtCore.Qt.PenStyle.DashLine))
    median_line.hide()
    plot.addItem(median_line)
    plot.hide()
    layout.addWidget(plot, 1)

    legend = QtWidgets.QLabel(
        "Blue: low third, a confident extreme. Grey: middle third, the unreliable zone. "
        "Amber: high third, a confident extreme. The dashed line is the median of the predictions shown."
    )
    legend.setWordWrap(True)
    legend.setStyleSheet("color: #9a9686; font-size: 11px;")
    legend.hide()
    layout.addWidget(legend)

    scores = QtWidgets.QLabel("")
    scores.setWordWrap(True)
    scores.setStyleSheet("color: #e6e2d4; font-size: 12px;")
    scores.hide()
    layout.addWidget(scores)

    state = {
        "history": history,
        "session_directory": session_directory,
        "mode": "live",
        "predictor": None,
        "live": None,
        "torch_missing": False,
        "last_live": 0.0,
        "expanded": False,
    }

    def set_expanded(expanded):
        state["expanded"] = bool(expanded)
        plot.setVisible(bool(expanded))
        legend.setVisible(bool(expanded))
        scores.setVisible(bool(expanded) and bool(scores.text()))
        if expanded:
            panel.setMaximumHeight(16777215)
            panel.setMinimumHeight(220)
            panel.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
        else:
            panel.setMinimumHeight(0)
            panel.setMaximumHeight(150)
            panel.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Maximum)

    def apply_metadata(trained_on, caveat_text):
        title.setText(_title(trained_on))
        caveat.setText(caveat_text)

    def ensure_model():
        if state["predictor"] is not None:
            return True
        if state["torch_missing"]:
            return False
        try:
            from sniff_sync.attention.infer import LivePredictor, Predictor

            state["predictor"] = Predictor(session_directory=state["session_directory"])
            state["live"] = LivePredictor(predictor=state["predictor"])
        except ImportError as exc:
            state["torch_missing"] = True
            status.setText(str(exc))
            return False
        except (OSError, ValueError, FileNotFoundError, RuntimeError) as exc:
            status.setText("Could not load the attention model: %s" % exc)
            return False
        apply_metadata(state["predictor"].trained_on, state["predictor"].caveat)
        return True

    def show_result(result):
        times = np.asarray(result.time_seconds, dtype=float)
        values = np.asarray(result.prediction, dtype=float)
        set_expanded(True)
        if times.size == 0:
            trace.setData([], [])
            points.setData([])
            median_line.hide()
            status.setText("No complete 30-second window yet.")
            scores.setText("")
            scores.hide()
            return
        trace.setData(times, values)
        brushes = []
        for label in np.asarray(result.third):
            red, green, blue = _COLOUR.get(int(label), _COLOUR[UNKNOWN])
            brushes.append(pg.mkBrush(red, green, blue, 230))
        points.setData(x=times, y=values, brush=brushes, pen=None, size=8, symbol="o")
        if np.isfinite(result.median):
            median_line.setPos(float(result.median))
            median_line.show()
        else:
            median_line.hide()
        low = float(np.min(values))
        high = float(np.max(values))
        pad = 0.08
        plot.setYRange(min(0.0, low) - pad, max(1.0, high) + pad, padding=0)
        if float(np.nanmedian(times)) > 1e8:
            plot.setLabel("bottom", "Unix time (seconds)")
        else:
            plot.setLabel("bottom", "seconds")
        n_high = int(np.sum(result.median_high))
        n_low = int(result.median_high.size - n_high)
        thirds = np.asarray(result.third)
        n_bottom = int(np.sum(thirds == LOW))
        n_middle = int(np.sum(thirds == MIDDLE))
        n_top = int(np.sum(thirds == HIGH))
        where = "Live" if result.source == "live" else "Recording"
        note = ""
        if result.source == "live":
            note = " Each point is classed from the predictions up to that moment."
        status.setText(
            "%s. %d predictions. Median split: %d low, %d high. Thirds: %d low, %d middle, %d high.%s"
            % (where, times.size, n_low, n_high, n_bottom, n_middle, n_top, note)
        )
        if result.scores:
            scores.setText(format_scores(result.scores))
        elif result.source == "live":
            scores.setText("Live predictions have no true attention to score.")
        else:
            scores.setText("This recording has no attention labels, so accuracy is not reported.")
        scores.setVisible(True)
        legend.setVisible(True)

    def load_recording(path=None):
        if path is None:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(panel, "Open a recording")
            if not chosen:
                return None
            path = chosen
        if not ensure_model():
            return None
        predict_box.blockSignals(True)
        predict_box.setChecked(True)
        predict_box.blockSignals(False)
        state["mode"] = "recording"
        live_button.setEnabled(state["history"] is not None and hasattr(state["history"], "resample"))
        status.setText("Reading the recording…")
        QtWidgets.QApplication.processEvents()
        try:
            result = state["predictor"].predict_recording(path)
        except (OSError, ValueError, FileNotFoundError, RuntimeError) as exc:
            status.setText(str(exc))
            return None
        show_result(result)
        return result

    def follow_live():
        state["mode"] = "live"
        live_button.setEnabled(False)
        if state["live"] is not None:
            state["live"].reset()
        state["last_live"] = 0.0
        if not predict_box.isChecked():
            predict_box.setChecked(True)
        else:
            refresh_display()

    def on_toggle(checked):
        if not checked:
            state["mode"] = "live"
            live_button.setEnabled(False)
            set_expanded(False)
            status.setText("Prediction is off.")
            return
        set_expanded(True)
        if not ensure_model():
            return
        if state["mode"] == "recording":
            return
        refresh_display()

    def refresh_display():
        if not predict_box.isChecked() or state["mode"] != "live":
            return
        if not ensure_model():
            return
        now = time.monotonic()
        if now - state["last_live"] < 1.0:
            return
        state["last_live"] = now
        history_now = state["history"]
        if history_now is None or not hasattr(history_now, "resample"):
            status.setText("The live stream is not connected. Load a recording to score a saved session.")
            return
        try:
            window = history_now.resample()
        except (OSError, ValueError, RuntimeError) as exc:
            status.setText("The live window could not be read: %s" % exc)
            return
        if window.time_seconds.size < 300:
            status.setText(
                "Waiting for 30 seconds of breathing, pupil diameter, and the delta and alpha envelopes."
            )
            return
        try:
            result = state["live"].update(
                window.time_seconds,
                window.breathing,
                window.pupil_diameter,
                window.delta_envelope,
                window.alpha_envelope,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            status.setText("Attention prediction failed: %s" % exc)
            return
        show_result(result)

    predict_box.toggled.connect(on_toggle)
    load_button.clicked.connect(lambda: load_recording(None))
    live_button.clicked.connect(follow_live)
    set_expanded(False)

    panel.title_label = title
    panel.caveat_label = caveat
    panel.predict_box = predict_box
    panel.load_button = load_button
    panel.live_button = live_button
    panel.status_label = status
    panel.scores_label = scores
    panel.legend_label = legend
    panel.plot = plot
    panel.trace = trace
    panel.points = points
    panel.median_line = median_line
    panel.show_result = show_result
    panel.load_recording = load_recording
    panel.follow_live = follow_live
    panel.refresh_display = refresh_display
    panel.state = state
    return panel
