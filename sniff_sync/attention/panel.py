"""Attention panel for the live view.

It sits in the analytics row with the directed-coupling panel. Prediction is
off until it is switched on, so the rest of the window does not need PyTorch.
A loaded recording is scored once. The live stream, when the hub's history is
connected, adds one prediction a second after 30 seconds are buffered.
"""

from __future__ import annotations

import time

import numpy as np

from sniff_sync.attention.classify import format_scores, third_name
from sniff_sync.attention.model import SIMULATED_TRAINING_NOTE

_LOW = (61, 126, 196, 230)
_MIDDLE = (154, 150, 134, 140)
_HIGH = (208, 162, 72, 230)


def make_attention_panel(history=None, weights_path=None):
    """The analytics panel. ``history`` is the hub's rolling window, if the hub is running."""
    from PySide6 import QtCore
    from PySide6 import QtGui
    from PySide6 import QtWidgets
    import pyqtgraph as pg

    panel = QtWidgets.QWidget()
    panel.setObjectName("attention-prediction")
    panel.setAutoFillBackground(True)
    palette = panel.palette()
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#16180f"))
    panel.setPalette(palette)
    panel.setMinimumHeight(240)
    layout = QtWidgets.QVBoxLayout(panel)
    layout.setContentsMargins(8, 4, 8, 4)

    title = QtWidgets.QLabel("Attention")
    title.setStyleSheet("color: #f4f0e4; font-size: 16px; font-weight: 600;")
    layout.addWidget(title)

    caveat = QtWidgets.QLabel(SIMULATED_TRAINING_NOTE)
    caveat.setWordWrap(True)
    caveat.setStyleSheet("color: #e0a045; font-size: 12px;")
    layout.addWidget(caveat)

    controls = QtWidgets.QHBoxLayout()
    predict_box = QtWidgets.QCheckBox("Predict attention")
    predict_box.setStyleSheet("color: #e6e2d4;")
    open_button = QtWidgets.QPushButton("Open recording")
    live_button = QtWidgets.QPushButton("Use live stream")
    weights_button = QtWidgets.QPushButton("Load weights")
    for widget in (predict_box, open_button, live_button, weights_button):
        controls.addWidget(widget)
    controls.addStretch(1)
    layout.addLayout(controls)

    status = QtWidgets.QLabel("Attention prediction is off.")
    status.setWordWrap(True)
    status.setStyleSheet("color: #e6e2d4; font-size: 13px;")
    layout.addWidget(status)

    scores = QtWidgets.QLabel("")
    scores.setWordWrap(True)
    scores.setStyleSheet("color: #b7c4b0; font-size: 12px;")
    layout.addWidget(scores)

    plot = pg.PlotWidget(title="Predicted attention, 0 is a lapse and 1 is on task")
    plot.setLabel("left", "predicted attention")
    plot.setLabel("bottom", "time (seconds)")
    plot.showGrid(x=False, y=True, alpha=0.15)
    line = plot.plot(pen=pg.mkPen("#e6e2d4", width=1))
    brushes = {
        0: pg.mkBrush(*_LOW),
        1: pg.mkBrush(*_MIDDLE),
        2: pg.mkBrush(*_HIGH),
    }
    sizes = {0: 8, 1: 5, 2: 8}
    third_curves = {}
    for label in (0, 1, 2):
        third_curves[label] = plot.plot(
            pen=None,
            symbol="o",
            symbolSize=sizes[label],
            symbolBrush=brushes[label],
            symbolPen=None,
        )
    median_line = pg.InfiniteLine(
        angle=0,
        pen=pg.mkPen("#e6e2d4", width=1, style=QtCore.Qt.PenStyle.DashLine),
    )
    median_line.setVisible(False)
    plot.addItem(median_line)
    layout.addWidget(plot, 1)

    legend = QtWidgets.QLabel(
        "Colour is the thirds of the prediction. Blue is the low third and gold is the high third; "
        "those are the confident extremes. Grey is the middle third, where the estimate is least "
        "reliable. The dashed line is the median."
    )
    legend.setWordWrap(True)
    legend.setStyleSheet("color: #8e8a7c; font-size: 11px;")
    layout.addWidget(legend)

    state = {
        "history": history,
        "weights_path": weights_path or None,
        "model": None,
        "loaded_weights": None,
        "times": None,
        "traces": None,
        "labels": None,
        "recording_path": "",
        "stream": None,
        "result": None,
        "last_live": 0.0,
        "source": "",
    }

    def _set_caveat(note, simulated=True):
        caveat.setText(note or SIMULATED_TRAINING_NOTE)
        if simulated:
            caveat.setStyleSheet("color: #e0a045; font-size: 12px;")
        else:
            caveat.setStyleSheet("color: #b7c4b0; font-size: 12px;")

    def _ensure_model():
        if state["model"] is not None and state["loaded_weights"] == state["weights_path"]:
            return True
        try:
            from sniff_sync.attention.model import load_pretrained

            state["model"] = load_pretrained(state["weights_path"])
            state["loaded_weights"] = state["weights_path"]
        except Exception as exc:
            predict_box.blockSignals(True)
            predict_box.setChecked(False)
            predict_box.blockSignals(False)
            status.setText(str(exc))
            return False
        model = state["model"]
        _set_caveat(model.metadata.get("note"), simulated=model.trained_on == "simulated")
        state["stream"] = None
        return True

    def _clear_plot():
        line.setData([], [])
        for curve in third_curves.values():
            curve.setData([], [])
        median_line.setVisible(False)
        state["result"] = None

    def _show(result, source):
        state["result"] = result
        state["source"] = source
        times = np.asarray(result.time_seconds, dtype=float)
        values = np.asarray(result.prediction, dtype=float)
        if times.size == 0:
            _clear_plot()
            state["result"] = result
            status.setText(
                "Waiting for 30 seconds of breathing, pupil diameter, and the delta and alpha envelopes."
            )
            scores.setText("")
            return
        if np.nanmax(times) > 1e8:
            plot.setLabel("bottom", "Unix time (seconds)")
        else:
            plot.setLabel("bottom", "seconds")
        line.setData(times, values)
        for label, curve in third_curves.items():
            mask = result.third == label
            curve.setData(times[mask], values[mask])
        if np.isfinite(result.median):
            median_line.setPos(result.median)
            median_line.setVisible(True)
        else:
            median_line.setVisible(False)
        low = min(0.0, float(np.min(values)))
        high = max(1.0, float(np.max(values)))
        plot.setYRange(low - 0.05, high + 0.05, padding=0)
        name = third_name(int(result.third[-1]))
        if result.confident_extreme[-1]:
            band = "%s third, a confident extreme" % name
        else:
            band = "middle third, the unreliable zone"
        side = "at or above" if result.median_high[-1] else "below"
        where = "the session median" if source == "Recording" else "the running median"
        status.setText(
            "%s. Latest prediction %.2f, %s, %s %s (%.2f)."
            % (source, float(values[-1]), band, side, where, float(result.median))
        )
        if result.scores:
            scores.setText(format_scores(result.scores))
        elif state["labels"] is not None:
            scores.setText(format_scores(result.scores))
        else:
            scores.setText("No attention labels were found, so accuracy is not reported.")

    def _predict_recording():
        if state["traces"] is None or not _ensure_model():
            return
        from sniff_sync.attention.infer import predict_traces

        result = predict_traces(
            state["times"],
            state["traces"],
            labels=state["labels"],
            predictor=state["model"],
            causal_classes=False,
        )
        label = "Recording"
        if state["recording_path"]:
            label = "Recording %s" % state["recording_path"]
        _show(result, label)

    def _push_live(window):
        times = np.asarray(getattr(window, "time_seconds", []), dtype=float)
        if times.size == 0:
            status.setText(
                "Waiting for breathing, pupil diameter, and electroencephalography on the live window."
            )
            return
        traces = np.vstack(
            [
                np.asarray(window.breathing, dtype=float),
                np.asarray(window.pupil_diameter, dtype=float),
                np.asarray(window.delta_envelope, dtype=float),
                np.asarray(window.alpha_envelope, dtype=float),
            ]
        )
        if state["stream"] is None:
            from sniff_sync.attention.infer import AttentionStream

            state["stream"] = AttentionStream(
                state["model"].predict_features,
                channel_std=state["model"].channel_std,
            )
        state["stream"].push(times, traces)
        result = state["stream"].as_prediction(
            trained_on=state["model"].trained_on,
            note=state["model"].metadata.get("note") or SIMULATED_TRAINING_NOTE,
        )
        _show(result, "Live")

    def _on_toggle(checked):
        if not checked:
            status.setText("Attention prediction is off.")
            return
        if state["traces"] is not None:
            _predict_recording()
            return
        if state["history"] is None:
            status.setText(
                "Predict attention is on. Open a recording, or run the hub so the live streams are available."
            )
            return
        status.setText("Live stream. The first prediction arrives after 30 seconds.")
        state["last_live"] = 0.0

    def _on_open():
        path = QtWidgets.QFileDialog.getExistingDirectory(panel, "Open a session directory")
        if path:
            load_recording(path)

    def _on_weights():
        path, _chosen = QtWidgets.QFileDialog.getOpenFileName(
            panel, "Load attention weights", "", "Checkpoint (*.pt)"
        )
        if path:
            set_weights(path)

    def load_recording(path):
        try:
            from sniff_sync.attention.recording import load_aligned_recording

            times, traces, labels = load_aligned_recording(path)
        except Exception as exc:
            status.setText(str(exc))
            return False
        state["times"] = times
        state["traces"] = traces
        state["labels"] = labels
        state["recording_path"] = str(path)
        state["stream"] = None
        if predict_box.isChecked():
            _predict_recording()
        else:
            status.setText("Recording loaded (%s). Turn on Predict attention to score it." % path)
            scores.setText("")
        return True

    def use_live():
        state["times"] = None
        state["traces"] = None
        state["labels"] = None
        state["recording_path"] = ""
        state["stream"] = None
        _clear_plot()
        scores.setText("")
        if predict_box.isChecked():
            status.setText("Live stream. The first prediction arrives after 30 seconds.")
            state["last_live"] = 0.0
        else:
            status.setText("Attention prediction is off.")

    def set_weights(path):
        state["weights_path"] = str(path) if path else None
        state["model"] = None
        state["loaded_weights"] = None
        state["stream"] = None
        if predict_box.isChecked() and state["traces"] is not None:
            _predict_recording()

    def refresh_display():
        try:
            if not predict_box.isChecked() or state["traces"] is not None or state["history"] is None:
                return
            now = time.monotonic()
            if now - state["last_live"] < 1.0:
                return
            state["last_live"] = now
            if not _ensure_model():
                return
            window = state["history"].resample()
            _push_live(window)
        except Exception as exc:
            status.setText("Attention prediction stopped: %s" % exc)

    predict_box.toggled.connect(_on_toggle)
    open_button.clicked.connect(_on_open)
    live_button.clicked.connect(use_live)
    weights_button.clicked.connect(_on_weights)

    panel.history = history
    panel.predict_box = predict_box
    panel.open_button = open_button
    panel.live_button = live_button
    panel.weights_button = weights_button
    panel.caveat_label = caveat
    panel.status_label = status
    panel.scores_label = scores
    panel.legend_label = legend
    panel.plot = plot
    panel.line = line
    panel.third_curves = third_curves
    panel.median_line = median_line
    panel.load_recording = load_recording
    panel.use_live = use_live
    panel.set_weights = set_weights
    panel.refresh_display = refresh_display
    panel._state = state
    return panel
