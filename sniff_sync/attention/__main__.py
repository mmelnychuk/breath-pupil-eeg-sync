"""Predict attention for a recording, or train a new set of weights.

    python -m sniff_sync.attention predict recordings/P01
    python -m sniff_sync.attention train --recordings recordings/P01 --output recordings/attention_real.pt
    python -m sniff_sync.attention train --simulated --sessions 8 --seconds 120 --output /tmp/attention.pt
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from sniff_sync.attention.classify import format_scores, third_name


def _write_table(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["unix_time", "attention", "third", "confident_extreme", "above_median"])
        for index in range(result.prediction.size):
            writer.writerow(
                [
                    "%.6f" % float(result.time_seconds[index]),
                    "%.6f" % float(result.prediction[index]),
                    third_name(int(result.third[index])),
                    "yes" if result.confident_extreme[index] else "no",
                    "yes" if result.median_high[index] else "no",
                ]
            )
    return path


def _predict(args):
    from sniff_sync.attention.infer import predict_traces
    from sniff_sync.attention.recording import load_aligned_recording

    times, traces, labels = load_aligned_recording(
        args.session,
        pupil_offset=args.pupil_offset,
        channels=[name.strip() for name in args.channels.split(",") if name.strip()] or None,
    )
    result = predict_traces(times, traces, labels=labels, weights_path=args.weights or None)
    destination = Path(args.output) if args.output else Path(args.session) / "attention_prediction.csv"
    _write_table(destination, result)
    print(result.note)
    print("Wrote %d predictions to %s." % (result.prediction.size, destination))
    if result.prediction.size:
        print(
            "Latest prediction %.3f (%s third)."
            % (float(result.prediction[-1]), third_name(int(result.third[-1])))
        )
    print(format_scores(result.scores))
    return 0


def _train(args):
    from sniff_sync.attention.train import records_from_recordings, records_from_simulator, train_model

    if args.simulated:
        train_records, validation_records = records_from_simulator(
            n_sessions=args.sessions,
            duration_seconds=args.seconds,
            seed=args.seed,
            coupled=not args.null,
            n_validation=args.validation_sessions,
        )
        trained_on = "simulated"
    else:
        if not args.recordings:
            raise ValueError("Pass --recordings, or pass --simulated to train on the oscillator.")
        train_records = records_from_recordings(args.recordings, pupil_offset=args.pupil_offset)
        validation_records = None
        trained_on = "labelled recordings"
    summary = train_model(
        train_records,
        validation_records,
        output=args.output,
        epochs=args.epochs,
        seed=args.seed,
        trained_on=trained_on,
    )
    metadata = summary["metadata"]
    print("Saved %s." % summary["path"])
    print(
        "Best epoch %d, validation correlation %.3f, %d training windows."
        % (metadata["best_epoch"], metadata["best_val_r"], metadata["n_train_windows"])
    )
    print(metadata["note"])
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict attention, or train the model on labels or on the simulator.")
    commands = parser.add_subparsers(dest="command", required=True)

    predict = commands.add_parser("predict", help="Score one session directory and write a table.")
    predict.add_argument("session", help="Directory with breathing.csv, eeg.csv, and a pupil file.")
    predict.add_argument("--weights", default="", help="Checkpoint to use. The default is the shipped simulated model.")
    predict.add_argument("--output", default="", help="Where to write the table. Default: SESSION/attention_prediction.csv")
    predict.add_argument("--pupil-offset", type=float, default=None, help="Pupil time minus Unix time, if the export is still on Pupil's clock.")
    predict.add_argument("--channels", default="", help="Comma-separated electroencephalography channels. Default: AF3, AF4, F3, F4.")

    train = commands.add_parser("train", help="Train on labelled recordings, or on simulated sessions.")
    train.add_argument("--recordings", nargs="*", default=[], help="Session directories, or a folder that contains them.")
    train.add_argument("--simulated", action="store_true", help="Train on the coupled-oscillator simulator instead of recordings.")
    train.add_argument("--null", action="store_true", help="With --simulated, hold coupling and phase noise at their session means.")
    train.add_argument("--sessions", type=int, default=8, help="Simulated training sessions. The shipped model used 80.")
    train.add_argument("--validation-sessions", type=int, default=None, help="Extra simulated sessions for early stopping.")
    train.add_argument("--seconds", type=float, default=120.0, help="Length of each simulated session. The shipped model used 480.")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--pupil-offset", type=float, default=None)
    train.add_argument("--output", required=True, help="Where to write the checkpoint, including the channel scaling.")

    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            return _predict(args)
        return _train(args)
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
