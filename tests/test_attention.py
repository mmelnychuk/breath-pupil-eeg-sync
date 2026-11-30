"""Attention windows, classifications, the shipped model, and the analytics panel."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from sniff_sync.attention.classify import (
    accuracy_report,
    causal_median_high,
    causal_tertile_labels,
    median_high,
    tertile_edges,
    tertile_labels,
)
from sniff_sync.attention.infer import AttentionStream
from sniff_sync.attention.oscillator import observation_traces, simulate_session
from sniff_sync.attention.preprocess import (
    WINDOW_SAMPLES,
    channel_standard_deviation,
    prediction_end_indices,
    prepare_windows,
    resample_uniform,
    training_end_indices,
)


def _torch_available():
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _oscillation(n_samples=500, seed=0):
    generator = np.random.default_rng(seed)
    times = np.arange(n_samples) / 10.0
    phase = 2.0 * np.pi * 0.25 * times
    traces = np.vstack(
        [
            np.sin(phase),
            np.sin(phase + 0.4),
            2.0 * np.sin(phase + 1.0),
            1.5 * np.sin(phase + 2.0),
        ]
    )
    traces = traces + 0.01 * generator.normal(size=traces.shape)
    return times, traces


class PreprocessTests(unittest.TestCase):
    def test_windows_have_twelve_channels_and_ignore_the_future(self):
        _times, traces = _oscillation()
        features, kept = prepare_windows(traces, [299, 399])
        self.assertEqual(features.shape, (2, 12, WINDOW_SAMPLES))
        self.assertEqual(list(kept), [299, 399])
        # A window is scaled only when a standard deviation is supplied.
        scale = np.full(12, 2.0)
        scaled, _kept = prepare_windows(traces, [299], channel_std=scale)
        self.assertTrue(np.allclose(scaled[0], features[0] / 2.0))

        changed = traces.copy()
        changed[:, 300:] += 10.0
        earlier, _kept = prepare_windows(changed, [299])
        self.assertTrue(np.allclose(earlier[0], features[0]))
        later, _kept = prepare_windows(changed, [399])
        self.assertFalse(np.allclose(later[0], features[1]))

        gappy = traces.copy()
        gappy[0, 350] = np.nan
        _features, kept = prepare_windows(gappy, [299, 399])
        self.assertEqual(list(kept), [299])

    def test_the_training_grid_matches_the_eighty_session_run(self):
        # 480 seconds at 10 hertz, with the first 14 one-second windows dropped.
        ends = training_end_indices(4800)
        self.assertEqual(ends.size, 437)
        self.assertEqual(int(ends[0]), 439)
        self.assertEqual(int(ends[-1]), 4799)
        live = prediction_end_indices(4800)
        self.assertEqual(int(live[0]), 299)
        self.assertEqual(live.size, 451)

    def test_resample_stays_inside_the_recorded_times(self):
        times = np.array([0.0, 0.05, 0.11, 0.2, 0.33])
        values = np.array([0.0, 1.0, 0.0, -1.0, 0.0])
        grid, output = resample_uniform(times, values, rate_hz=10.0)
        self.assertGreaterEqual(grid[0], times[0] - 1e-9)
        self.assertLessEqual(grid[-1], times[-1] + 1e-9)
        self.assertAlmostEqual(float(np.median(np.diff(grid))), 0.1, places=6)
        self.assertEqual(output.shape, grid.shape)
        self.assertTrue(np.isfinite(output).all())
        # The population standard deviation is over windows and time, one value per channel.
        features, _kept = prepare_windows(_oscillation(n_samples=360)[1], prediction_end_indices(360))
        scale = channel_standard_deviation(features)
        self.assertEqual(scale.shape, (12,))
        self.assertTrue(np.all(scale > 0))


class ClassifyTests(unittest.TestCase):
    def test_thirds_and_the_median_split(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        low, high = tertile_edges(values)
        self.assertAlmostEqual(low, 8.0 / 3.0)
        self.assertAlmostEqual(high, 13.0 / 3.0)
        self.assertEqual(list(tertile_labels(values)), [0, 0, 1, 1, 2, 2])
        flags, threshold = median_high(values)
        self.assertAlmostEqual(threshold, 3.5)
        self.assertEqual(list(flags), [False, False, False, True, True, True])

        true = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        predicted = np.array([0.15, 0.25, 0.85, 0.65, 0.2, 0.95])
        scores = accuracy_report(true, predicted)
        self.assertEqual(scores["n"], 6)
        self.assertAlmostEqual(scores["true_median"], 0.5)
        self.assertAlmostEqual(scores["median_split_accuracy"], 4.0 / 6.0)
        self.assertAlmostEqual(scores["thirds_accuracy"], 0.5)
        self.assertAlmostEqual(scores["extreme_thirds_accuracy"], 0.5)
        self.assertAlmostEqual(scores["both_extreme_accuracy"], 2.0 / 3.0)
        self.assertEqual(scores["n_extreme_predictions"], 4)
        self.assertEqual(scores["n_both_extreme"], 3)

        perfect = np.linspace(0.0, 1.0, 9)
        perfect_scores = accuracy_report(perfect, perfect)
        for key in (
            "median_split_accuracy",
            "thirds_accuracy",
            "extreme_thirds_accuracy",
            "both_extreme_accuracy",
        ):
            self.assertAlmostEqual(perfect_scores[key], 1.0)

    def test_live_classes_do_not_use_later_predictions(self):
        values = np.array([5.0, 1.0, 4.0, 2.0, 3.0, 0.0])
        labels = causal_tertile_labels(values)
        high, _threshold = causal_median_high(values)
        for index in range(1, values.size):
            self.assertEqual(int(labels[index - 1]), int(causal_tertile_labels(values[:index])[-1]))
            earlier, _median = causal_median_high(values[:index])
            self.assertEqual(bool(high[index - 1]), bool(earlier[-1]))
        # The newest point of a rising series is high; a later drop is not.
        rising = causal_median_high(np.array([1.0, 3.0]))[0]
        self.assertTrue(bool(rising[-1]))
        dropped, _median = causal_median_high(np.array([5.0, 1.0]))
        self.assertFalse(bool(dropped[-1]))


class StreamTests(unittest.TestCase):
    def test_a_sliding_window_does_not_read_future_samples(self):
        def mean_of_first_channel(features):
            return features[:, 0, :].mean(axis=1)

        _times, traces = _oscillation(n_samples=500, seed=1)
        times = _times
        first = AttentionStream(mean_of_first_channel)
        whole = AttentionStream(mean_of_first_channel)
        first.push(times[:320], traces[:, :320])
        whole.push(times, traces)
        self.assertGreaterEqual(len(first.prediction), 1)
        self.assertEqual(first.time_seconds, whole.time_seconds[: len(first.time_seconds)])
        self.assertTrue(np.allclose(first.prediction, whole.prediction[: len(first.prediction)]))

        changed = traces.copy()
        changed[:, 320:] += 5.0
        untouched = AttentionStream(mean_of_first_channel)
        untouched.push(times[:320], changed[:, :320])
        self.assertTrue(np.allclose(untouched.prediction, first.prediction))

        stepped = AttentionStream(mean_of_first_channel)
        stepped.push(times[:320], traces[:, :320])
        stepped.push(times[300:], traces[:, 300:])
        self.assertTrue(np.allclose(stepped.prediction, whole.prediction))
        self.assertEqual(stepped.time_seconds, whole.time_seconds)


class SimulatorTests(unittest.TestCase):
    def test_a_short_session_has_four_finite_traces_and_attention_in_range(self):
        session = simulate_session(duration_seconds=35, seed=2, session_id=0)
        traces = observation_traces(session)
        self.assertEqual(traces.shape, (4, session.attention.size))
        self.assertTrue(np.isfinite(traces).all())
        self.assertGreaterEqual(float(session.attention.min()), 0.0)
        self.assertLessEqual(float(session.attention.max()), 1.0)
        self.assertEqual(session.sample_rate_hz, 10.0)


class RecordingTests(unittest.TestCase):
    def test_a_session_directory_is_aligned_at_ten_hertz(self):
        from sniff_sync.attention.recording import load_aligned_recording
        from sniff_sync.eeg_channels import EPOC_CHANNELS
        from sniff_sync.records import BreathingLog, EegLog, PupilDiameterLog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = 1_700_000_000.0
            duration = 12.0
            breath = BreathingLog(root / "breathing.csv")
            for stamp in np.arange(0.0, duration, 0.05):
                breath.write_sample(base + float(stamp), 0.3 * np.sin(2.0 * np.pi * 0.25 * stamp))
            breath.close()
            eeg = EegLog(root / "eeg.csv")
            for stamp in np.arange(0.0, duration, 1.0 / 32.0):
                sample = 400.0 + 40.0 * np.sin(2.0 * np.pi * 2.0 * stamp) + 25.0 * np.sin(2.0 * np.pi * 10.0 * stamp)
                eeg.write_sample(base + float(stamp), {name: sample for name in EPOC_CHANNELS})
            eeg.close()
            pupil = PupilDiameterLog(root / "pupil_diameter.csv")
            for stamp in np.arange(0.0, duration, 0.025):
                for eye in (0, 1):
                    pupil.write_sample(base + float(stamp), eye, 4.0 + 0.1 * np.sin(2.0 * np.pi * 0.2 * stamp))
            pupil.close()
            with open(root / "attention.csv", "w", newline="") as handle:
                handle.write("unix_time,attention\n")
                for stamp in np.arange(0.0, duration, 0.5):
                    handle.write("%.6f,%.3f\n" % (base + float(stamp), 0.25 + 0.5 * stamp / duration))
            times, traces, labels = load_aligned_recording(root)
            self.assertEqual(traces.shape[0], 4)
            self.assertEqual(traces.shape[1], times.size)
            self.assertAlmostEqual(float(np.median(np.diff(times))), 0.1, places=2)
            self.assertGreater(int(np.isfinite(traces).sum()), 0)
            self.assertTrue(np.isfinite(labels).any())
            self.assertGreater(float(np.nanmin(labels)), 0.2)
            self.assertLess(float(np.nanmax(labels)), 0.8)


class GuiTests(unittest.TestCase):
    def test_the_analytics_row_has_an_attention_option(self):
        from PySide6 import QtWidgets

        from sniff_sync.simulate import Session
        from sniff_sync.viz import Monitor

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        temporary = tempfile.TemporaryDirectory()
        session = Session(temporary.name, enable_coupling=False)
        session.start()
        try:
            window = Monitor(session.feed, history=session.hub.history)
            window.timer.stop()
            window.show()
            app.processEvents()
            self.assertEqual(window.analytics_heading.text(), "Analytics")
            self.assertIn("attention", window._panels)
            self.assertIs(window._panels["attention"], window.attention_panel)
            self.assertGreaterEqual(window._bottom_layout.indexOf(window.attention_panel), 0)
            self.assertGreaterEqual(window._bottom_layout.indexOf(window.coupling_panel), 0)
            self.assertIn("coupling", window._panels)
            self.assertFalse(window.attention_panel.predict_box.isChecked())
            self.assertEqual(window.attention_panel.predict_box.text(), "Predict attention")
            self.assertEqual(window.attention_panel.open_button.text(), "Open recording")
            self.assertIn("simulated", window.attention_panel.caveat_label.text().lower())
            self.assertIn("confident extreme", window.attention_panel.legend_label.text())
            self.assertIs(window.attention_panel.history, session.hub.history)

            panel = window.attention_panel
            panel.predict_box.setChecked(True)
            app.processEvents()
            self.assertIn("Live stream", panel.status_label.text())
            # The same control, with no live history, asks for a recording
            # instead of scoring an empty stream.
            panel.predict_box.setChecked(False)
            panel._state["history"] = None
            panel.history = None
            panel.predict_box.setChecked(True)
            app.processEvents()
            self.assertIn("Open a recording", panel.status_label.text())
            self.assertFalse(panel.load_recording(temporary.name + "/missing"))
            self.assertIn("breathing.csv", panel.status_label.text())
            panel.predict_box.setChecked(False)
            window.close()
            app.processEvents()
        finally:
            session.stop()
            temporary.cleanup()


@unittest.skipUnless(_torch_available(), "PyTorch is not installed")
class TorchTests(unittest.TestCase):
    def test_the_shipped_weights_load_and_score_a_batch(self):
        from sniff_sync.attention.model import load_pretrained

        model = load_pretrained()
        self.assertEqual(model.trained_on, "simulated")
        self.assertEqual(model.channel_std.shape, (12,))
        self.assertTrue(np.all(model.channel_std > 0))
        self.assertEqual(int(model.metadata["best_epoch"]), 27)
        self.assertIn("phase noise", model.metadata["note"])
        features = np.zeros((4, 12, WINDOW_SAMPLES), dtype=np.float32)
        predicted = model.predict_features(features)
        self.assertEqual(predicted.shape, (4,))
        self.assertTrue(np.isfinite(predicted).all())
        self.assertTrue(np.allclose(predicted, predicted[0]))

    def test_inference_on_a_simulated_session(self):
        from sniff_sync.attention.infer import predict_traces
        from sniff_sync.attention.model import load_pretrained

        session = simulate_session(duration_seconds=45, seed=5, session_id=1)
        times = np.arange(session.attention.size) / session.sample_rate_hz
        traces = observation_traces(session)
        model = load_pretrained()
        result = predict_traces(times, traces, labels=session.attention, predictor=model)
        expected = prediction_end_indices(traces.shape[1])
        self.assertEqual(result.prediction.shape, expected.shape)
        self.assertTrue(np.isfinite(result.prediction).all())
        self.assertAlmostEqual(float(result.time_seconds[0]), 29.9, places=6)
        self.assertEqual(result.third.shape, result.prediction.shape)
        self.assertEqual(result.confident_extreme.shape, result.prediction.shape)
        self.assertIsNotNone(result.scores)
        self.assertEqual(result.scores["n"], int(result.prediction.size))
        self.assertIn("simulated", result.note)
        reversed_traces = traces[:, ::-1]
        other = predict_traces(times, reversed_traces, predictor=model)
        self.assertFalse(np.allclose(result.prediction, other.prediction))

    def test_training_on_simulated_sessions_writes_a_loadable_checkpoint(self):
        from sniff_sync.attention.model import load_pretrained
        from sniff_sync.attention.train import records_from_simulator, train_model

        train_records, validation_records = records_from_simulator(
            n_sessions=1,
            duration_seconds=40,
            seed=7,
            n_validation=1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attention.pt"
            summary = train_model(
                train_records,
                validation_records,
                output=path,
                epochs=1,
                min_epochs=1,
                patience=1,
                seed=7,
                trained_on="simulated",
            )
            self.assertTrue(path.is_file())
            self.assertEqual(summary["metadata"]["n_train_windows"] > 0, True)
            loaded = load_pretrained(path)
            self.assertEqual(loaded.channel_std.shape, (12,))
            self.assertEqual(loaded.trained_on, "simulated")

    def test_the_panel_draws_a_simulated_recording(self):
        from PySide6 import QtWidgets

        from sniff_sync.attention.panel import make_attention_panel

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        session = simulate_session(duration_seconds=45, seed=9, session_id=2)
        panel = make_attention_panel()
        host = QtWidgets.QMainWindow()
        host.setCentralWidget(panel)
        host.show()
        panel._state["times"] = np.arange(session.attention.size) / 10.0
        panel._state["traces"] = observation_traces(session)
        panel._state["labels"] = session.attention
        panel.predict_box.setChecked(True)
        app.processEvents()
        result = panel._state["result"]
        self.assertIsNotNone(result)
        self.assertGreater(result.prediction.size, 0)
        drawn = list(panel.line.getData()[0])
        self.assertEqual(len(drawn), result.prediction.size)
        self.assertIn("Recording", panel.status_label.text())
        self.assertIn("%", panel.scores_label.text())
        self.assertIn("simulated", panel.caveat_label.text().lower())
        self.assertTrue(panel.median_line.isVisible())
        host.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
