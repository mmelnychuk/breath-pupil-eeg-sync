"""Attention windows, scores, the shipped network, and the analytics switch."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from sniff_sync.attention.classify import (
    HIGH,
    LOW,
    MIDDLE,
    UNKNOWN,
    accuracy_report,
    causal_median_high,
    causal_thirds,
    session_median_high,
    session_thirds,
)
from sniff_sync.attention.constants import N_CHANNELS, WINDOW_SAMPLES
from sniff_sync.attention.preprocess import (
    apply_channel_std,
    detrend_windows,
    end_indices,
    hilbert_sin_cos,
    window_features,
)


class PreprocessTests(unittest.TestCase):
    def test_windows_have_twelve_channels_of_three_hundred_samples(self):
        rng = np.random.default_rng(0)
        traces = rng.normal(size=(4, 800))
        features, ends = window_features(traces)
        self.assertEqual(features.shape[1:], (N_CHANNELS, WINDOW_SAMPLES))
        self.assertEqual(features.shape[0], ends.size)
        self.assertEqual(int(ends[0]), WINDOW_SAMPLES - 1)
        self.assertEqual(int(ends[1] - ends[0]), 10)
        self.assertLessEqual(int(ends[-1]), traces.shape[1] - 1)
        detrended = features[:, :4]
        self.assertLess(float(np.max(np.abs(detrended.mean(axis=-1)))), 1e-5)
        phase = features[:, 4:]
        self.assertLessEqual(float(np.max(np.abs(phase))), 1.0 + 1e-5)

    def test_a_straight_line_is_removed(self):
        line = np.linspace(-3.0, 5.0, WINDOW_SAMPLES, dtype=np.float64)
        windows = np.stack([line, line[::-1]], axis=0)[None, :, :]
        flat = detrend_windows(windows)
        self.assertLess(float(np.max(np.abs(flat))), 1e-5)

    def test_phase_features_match_the_sine_and_cosine_of_the_window(self):
        tone = np.sin(2 * np.pi * 0.25 * np.arange(WINDOW_SAMPLES) / 10.0)
        windows = np.broadcast_to(tone, (1, 4, WINDOW_SAMPLES)).copy()
        phase = hilbert_sin_cos(windows)
        self.assertEqual(phase.shape, (1, 8, WINDOW_SAMPLES))
        self.assertTrue(np.allclose(phase[:, :4] ** 2 + phase[:, 4:] ** 2, 1.0, atol=1e-4))

    def test_a_window_does_not_read_samples_after_its_end(self):
        rng = np.random.default_rng(1)
        traces = rng.normal(size=(4, 900))
        features, ends = window_features(traces)
        index = 4
        end = int(ends[index])
        future = traces.copy()
        future[:, end + 1 :] += 25.0
        changed, changed_ends = window_features(future)
        self.assertEqual(int(changed_ends[index]), end)
        np.testing.assert_allclose(features[index], changed[index], atol=1e-6)
        past = traces.copy()
        past[:, end] += 4.0
        moved, _ends = window_features(past)
        self.assertFalse(np.allclose(features[index], moved[index], atol=1e-5))

    def test_channel_scales_divide_each_channel(self):
        features = np.ones((2, N_CHANNELS, WINDOW_SAMPLES), dtype=np.float32)
        scale = np.arange(1, N_CHANNELS + 1, dtype=np.float64)
        scaled = apply_channel_std(features, scale)
        for channel, value in enumerate(scale):
            self.assertAlmostEqual(float(scaled[0, channel, 0]), 1.0 / float(value), places=5)


class ClassificationTests(unittest.TestCase):
    def test_median_and_thirds_on_a_known_series(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        high, threshold = session_median_high(values)
        self.assertAlmostEqual(threshold, 3.5)
        np.testing.assert_array_equal(high, [False, False, False, True, True, True])
        labels, low_edge, high_edge = session_thirds(values)
        self.assertAlmostEqual(low_edge, float(np.quantile(values, 1.0 / 3.0)))
        self.assertAlmostEqual(high_edge, float(np.quantile(values, 2.0 / 3.0)))
        self.assertEqual(int(labels[0]), LOW)
        self.assertEqual(int(labels[-1]), HIGH)
        self.assertEqual(int(labels[2]), MIDDLE)
        self.assertIn(MIDDLE, labels)
        short, _low, _high = session_thirds(np.array([1.0, 2.0]))
        self.assertTrue(np.all(short == UNKNOWN))

    def test_causal_labels_ignore_later_samples(self):
        values = np.array([0.1, 0.2, 0.4, 0.8, 0.9, 0.05])
        labels = causal_thirds(values)
        self.assertEqual(int(labels[0]), UNKNOWN)
        self.assertEqual(int(labels[1]), UNKNOWN)
        for index in range(values.size):
            prefix, _low, _high = session_thirds(values[: index + 1])
            self.assertEqual(int(labels[index]), int(prefix[-1]))
        changed = values.copy()
        changed[-1] = 5.0
        relabelled = causal_thirds(changed)
        np.testing.assert_array_equal(labels[:-1], relabelled[:-1])
        self.assertFalse(np.array_equal(labels, relabelled))
        median_labels = causal_median_high(values)
        for index in range(values.size):
            prefix, _threshold = session_median_high(values[: index + 1])
            self.assertEqual(bool(median_labels[index]), bool(prefix[-1]))

    def test_accuracy_uses_the_true_median_and_each_series_own_thirds(self):
        true = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        predicted = np.array([0.15, 0.8, 0.25, 0.7, 0.2, 0.95])
        report = accuracy_report(true, predicted)
        threshold = float(np.median(true))
        median_accuracy = float(np.mean((true >= threshold) == (predicted >= threshold)))
        self.assertAlmostEqual(report["median_accuracy"], median_accuracy)
        true_third, _a, _b = session_thirds(true)
        pred_third, _c, _d = session_thirds(predicted)
        match = true_third == pred_third
        extreme_true = (true_third == LOW) | (true_third == HIGH)
        both = extreme_true & ((pred_third == LOW) | (pred_third == HIGH))
        self.assertAlmostEqual(report["thirds_accuracy"], float(np.mean(match)))
        self.assertAlmostEqual(report["extreme_accuracy"], float(np.mean(match[extreme_true])))
        self.assertAlmostEqual(report["both_extreme_accuracy"], float(np.mean(match[both])))
        self.assertEqual(report["n"], 6)


class ModelTests(unittest.TestCase):
    def test_the_shipped_network_loads_and_runs(self):
        from sniff_sync.attention.model import ConvGRU, load_checkpoint, torch_available

        if not torch_available():
            self.skipTest("PyTorch is not installed")
        import torch

        model, scale, metadata = load_checkpoint()
        self.assertIsInstance(model, ConvGRU)
        self.assertEqual(scale.shape, (N_CHANNELS,))
        self.assertTrue(np.all(np.isfinite(scale) & (scale > 0)))
        self.assertEqual(metadata.get("trained_on"), "simulated")
        self.assertIn("simulated", str(metadata.get("caveat")).lower())
        self.assertIn("phase noise", str(metadata.get("caveat")).lower())
        blank = torch.zeros(2, N_CHANNELS, WINDOW_SAMPLES)
        model.eval()
        with torch.no_grad():
            first = model(blank)
            second = model(blank)
        self.assertEqual(tuple(first.shape), (2,))
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.isfinite(first).all())


class InferenceTests(unittest.TestCase):
    def test_a_short_simulated_session_predicts_once_a_second_after_thirty_seconds(self):
        from sniff_sync.attention.infer import LivePredictor, Predictor
        from sniff_sync.attention.model import torch_available
        from sniff_sync.attention.simulate import simulate_session

        if not torch_available():
            self.skipTest("PyTorch is not installed")
        session = simulate_session(duration_seconds=45, seed=3)
        result = Predictor().predict_traces(
            session.breathing,
            session.pupil,
            session.delta,
            session.alpha,
            attention=session.attention,
            sample_rate_hz=session.sample_rate_hz,
        )
        self.assertGreaterEqual(result.prediction.size, 10)
        self.assertTrue(np.isfinite(result.prediction).all())
        self.assertAlmostEqual(float(result.time_seconds[0]), 29.9, places=5)
        self.assertEqual(result.trained_on, "simulated")
        self.assertIn("simulated", result.caveat.lower())
        self.assertIsNotNone(result.scores)
        self.assertEqual(result.scores["n"], result.prediction.size)
        self.assertEqual(result.median_high.shape, result.prediction.shape)
        self.assertEqual(result.third.shape, result.prediction.shape)
        self.assertTrue(set(np.unique(result.third)).issubset({LOW, MIDDLE, HIGH}))

        # The first window ends at sample 299. Samples after that must not move it.
        end = 299
        mutated_breath = session.breathing.copy()
        mutated_breath[end + 1 :] += 3.0
        again = Predictor().predict_traces(
            mutated_breath,
            session.pupil,
            session.delta,
            session.alpha,
            sample_rate_hz=session.sample_rate_hz,
        )
        np.testing.assert_allclose(result.prediction[0], again.prediction[0], atol=1e-5)

        live = LivePredictor(Predictor())
        time = np.arange(session.breathing.size) / session.sample_rate_hz
        first = live.update(time[:300], session.breathing[:300], session.pupil[:300], session.delta[:300], session.alpha[:300])
        self.assertEqual(first.prediction.size, 1)
        held = float(first.prediction[0])
        longer_breath = session.breathing.copy()
        longer_breath[300:] += 3.0
        second = live.update(time, longer_breath, session.pupil, session.delta, session.alpha)
        self.assertGreater(second.prediction.size, 1)
        self.assertAlmostEqual(float(second.prediction[0]), held, places=5)
        # The stored first prediction is the one from the short buffer, not a recompute.
        self.assertAlmostEqual(float(live.values[0]), held, places=5)

    def test_training_on_two_tiny_simulated_sessions_writes_a_checkpoint(self):
        from sniff_sync.attention.model import load_checkpoint, torch_available
        from sniff_sync.attention.train import train_on_simulated

        if not torch_available():
            self.skipTest("PyTorch is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "retrained.pt"
            path, history = train_on_simulated(
                destination,
                n_sessions=1,
                n_validation=1,
                seed=11,
                duration_seconds=40,
                epochs=1,
            )
            self.assertTrue(path.is_file())
            self.assertGreaterEqual(history["n_epochs"], 1)
            _model, scale, metadata = load_checkpoint(path)
            self.assertEqual(metadata.get("trained_on"), "simulated")
            self.assertEqual(scale.shape, (N_CHANNELS,))
            self.assertIn("phase noise", str(metadata.get("caveat")).lower())


class GuiTests(unittest.TestCase):
    def test_the_analytics_switch_is_wired_into_the_main_window(self):
        from PySide6 import QtWidgets

        from sniff_sync.attention.infer import AttentionResult
        from sniff_sync.viz import Monitor

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

        class _Feed:
            def snapshot(self):
                return {"pupil": [], "breath": [], "eeg": [], "triggers": []}

        window = Monitor(_Feed())
        window.timer.stop()
        try:
            self.assertIn("attention", window._panels)
            self.assertIs(window._panels["attention"], window.attention_panel)
            self.assertGreaterEqual(window._bottom_layout.indexOf(window.attention_panel), 0)
            self.assertGreater(
                window._bottom_layout.indexOf(window.attention_panel),
                window._bottom_layout.indexOf(window.coupling_panel),
            )
            self.assertFalse(window.attention_panel.predict_box.isChecked())
            self.assertIn("simulated", window.attention_panel.title_label.text().lower())
            self.assertIn("simulated", window.attention_panel.caveat_label.text().lower())
            self.assertIn("phase noise", window.attention_panel.caveat_label.text().lower())
            result = AttentionResult(
                time_seconds=np.array([0.0, 1.0, 2.0, 3.0]),
                prediction=np.array([0.2, 0.4, 0.7, 0.9]),
                median_high=np.array([False, False, True, True]),
                third=np.array([LOW, MIDDLE, MIDDLE, HIGH]),
                median=0.55,
                low_edge=0.3,
                high_edge=0.8,
                trained_on="simulated",
                caveat="Trained on simulated data.",
                scores=None,
                source="recording",
            )
            window.attention_panel.show_result(result)
            app.processEvents()
            drawn = list(window.attention_panel.trace.getData()[0])
            self.assertEqual(len(drawn), 4)
            self.assertIn("median split", window.attention_panel.status_label.text().lower())
            self.assertIn("middle", window.attention_panel.legend_label.text().lower())
            self.assertFalse(window.attention_panel.plot.isHidden())
        finally:
            window.close()

    def test_turning_prediction_on_reads_the_live_window(self):
        from types import SimpleNamespace

        from PySide6 import QtWidgets

        from sniff_sync.attention.model import torch_available
        from sniff_sync.attention_panel import make_attention_panel

        if not torch_available():
            self.skipTest("PyTorch is not installed")
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        count = {"calls": 0}

        class _History:
            def resample(self):
                count["calls"] += 1
                n = 360
                time = 1_700_000_000.0 + np.arange(n) / 10.0
                wave = np.sin(2 * np.pi * 0.25 * np.arange(n) / 10.0)
                return SimpleNamespace(
                    time_seconds=time,
                    breathing=0.2 * wave,
                    pupil_diameter=4.0 + 0.15 * wave,
                    delta_envelope=20.0 + wave,
                    alpha_envelope=16.0 + 0.4 * wave,
                )

        panel = make_attention_panel(history=_History())
        try:
            panel.predict_box.setChecked(True)
            app.processEvents()
            panel.state["last_live"] = 0.0
            panel.refresh_display()
            app.processEvents()
            self.assertGreaterEqual(count["calls"], 1)
            drawn = list(panel.trace.getData()[0])
            self.assertGreaterEqual(len(drawn), 1)
            self.assertIn("live", panel.status_label.text().lower())
            self.assertIn("simulated", panel.caveat_label.text().lower())
            self.assertFalse(panel.plot.isHidden())
        finally:
            panel.deleteLater()
            app.processEvents()


class ImportTests(unittest.TestCase):
    def test_importing_the_package_does_not_import_pytorch(self):
        code = (
            "import sniff_sync, sniff_sync.attention, sniff_sync.viz; "
            "import sys; raise SystemExit(0 if 'torch' not in sys.modules else 1)"
        )
        result = subprocess.run([sys.executable, "-c", code], check=False)
        self.assertEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
