"""Predict or train from the command line.

    python -m sniff_sync.attention predict recordings/P01
    python -m sniff_sync.attention train --simulated --sessions 8 --output attention_retrained.pt
    python -m sniff_sync.attention train --recording recordings/P01 --output attention_retrained.pt
"""

from __future__ import annotations

import argparse
import sys


def _need_torch():
    from sniff_sync.attention.model import torch_available

    if torch_available():
        return True
    print(
        "Attention prediction needs PyTorch. Install it with:\n  pip install -e '.[attention]'",
        file=sys.stderr,
    )
    return False


def _predict(args):
    if not _need_torch():
        return 1
    from sniff_sync.attention.classify import format_scores
    from sniff_sync.attention.infer import Predictor, write_prediction_csv

    try:
        result = Predictor(args.checkpoint).predict_recording(
            args.session,
            pupil_path=args.pupil or None,
            pupil_offset=args.pupil_offset,
            attention_path=args.attention or None,
        )
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(result.caveat)
    print("%d predictions." % result.prediction.size)
    if result.prediction.size:
        print(
            "Prediction range %.3f to %.3f. Median %.3f."
            % (float(result.prediction.min()), float(result.prediction.max()), float(result.median))
        )
    if result.scores:
        print(format_scores(result.scores))
    else:
        print("No attention.csv was found, so accuracy is not reported.")
    if args.output:
        path = write_prediction_csv(result, args.output)
        print("Wrote %s" % path)
    return 0


def _train(args):
    if not _need_torch():
        return 1
    from sniff_sync.attention.train import train_on_recordings, train_on_simulated

    try:
        if args.simulated:
            path, history = train_on_simulated(
                args.output,
                n_sessions=args.sessions,
                n_validation=args.validation_sessions,
                seed=args.seed,
                model_seed=args.model_seed,
                duration_seconds=args.duration,
                epochs=args.epochs,
            )
        else:
            if not args.recording:
                print("Pass --simulated, or one or more --recording directories.", file=sys.stderr)
                return 1
            path, history = train_on_recordings(
                args.output,
                args.recording,
                validation=args.validation,
                model_seed=args.model_seed,
                epochs=args.epochs,
            )
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print("Wrote %s" % path)
    print(
        "Best epoch %d, validation correlation %.3f."
        % (history["best_epoch"], history["best_val_mean_session_r"])
    )
    print("The window uses this file when it is saved as attention_model.pt in the session directory,")
    print("or when SNIFF_SYNC_ATTENTION_CHECKPOINT points at it. Otherwise it keeps the simulated weights.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Predict attention from breathing, pupil diameter, and the electroencephalography envelopes."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    predict = sub.add_parser("predict", help="Score a saved session.")
    predict.add_argument("session", help="Session directory with breathing.csv, eeg.csv, and a pupil file.")
    predict.add_argument("--checkpoint", default="", help="Weight file. Default: the simulated weights shipped with the package.")
    predict.add_argument("--pupil", default="", help="Pupil file, if it is not inside the session.")
    predict.add_argument("--pupil-offset", type=float, default=None, help="Pupil time minus Unix time, when the file is still on Pupil's clock.")
    predict.add_argument("--attention", default="", help="Label file. Default: attention.csv in the session, if it is there.")
    predict.add_argument("--output", default="", help="Where to write the prediction table.")
    predict.set_defaults(func=_predict)

    train = sub.add_parser("train", help="Train on simulated sessions or on labelled recordings.")
    train.add_argument("--simulated", action="store_true", help="Draw new sessions from the coupled-oscillator simulator.")
    train.add_argument("--sessions", type=int, default=8, help="Simulated training sessions. The published run used 80.")
    train.add_argument("--validation-sessions", type=int, default=2, help="Simulated validation sessions. The published run used 8.")
    train.add_argument("--duration", type=float, default=120.0, help="Seconds in each simulated session. The published run used 480.")
    train.add_argument("--seed", type=int, default=20261130, help="Simulator seed. 20261130 is the published training pool.")
    train.add_argument("--recording", action="append", default=[], help="A session directory that contains attention.csv. Repeat for several.")
    train.add_argument("--validation", action="append", default=[], help="Labelled recordings held out for early stopping.")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--model-seed", type=int, default=0)
    train.add_argument("--output", required=True, help="Where to write the weights.")
    train.set_defaults(func=_train)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
