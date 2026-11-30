# Attention from breathing, pupil diameter, and two electroencephalography envelopes

This predicts a hidden attention level for a session that this suite has already recorded, or for the live streams while a session is running. The level runs from 0, a lapse, to 1, on task. The weights shipped with the package were trained on simulated sessions. They have not been trained on a real recording. Until they are, treat every number as a demonstration of the pipeline.

## What the model is

The network is small. A window of 30 seconds goes through two convolutional layers, then a gated recurrent unit, then a single number. The number is the attention level at the last sample of that window. The training run that produced the shipped weights used 80 simulated sessions, held eight sessions out for early stopping, and kept the epoch with the best validation correlation. On a separate set of simulated sessions that the training run did not use to choose anything, the correlation was about 0.81 and a high/low split was right about 79 percent of the time. The same network scored at chance when the simulation was changed so that attention no longer affected the signals.

PyTorch is optional. The capture hub, the live view, and the coupling analysis run without it. Install it only when you want to predict or to train:

```bash
pip install -e '.[attention]'
```

## What goes in

Four traces, already on one grid at 10 hertz, 300 samples to a window:

| Channel | What it is |
| --- | --- |
| Breathing | Nasal pressure |
| Pupil diameter | Millimetres, both eyes when both are present |
| Delta envelope | Amplitude of the 1 to 4 hertz band |
| Alpha envelope | Amplitude of the 8 to 12 hertz band |

The two electroencephalography inputs are envelopes, not raw electrodes. That is what the simulator produced, and it is what the live window and the post-session reference already compute. The default electrodes are the frontal set AF3, AF4, F3 and F4. This headset has no electrode at Fz.

Each of the four traces is linearly detrended inside its own 30-second window. The sine and cosine of the Hilbert phase of that same window are then appended. The phase is estimated after a reflected pad, and the reflection is taken from inside the window, so the window does not see samples from later in the session. The result is 12 channels by 300 samples.

Each channel is divided by a standard deviation computed on the training sessions only. The mean is not subtracted again. Those 12 numbers are stored in the same file as the weights. The original training file had the weights and not the scaling; the copy in this package adds the scaling, recomputed on the 80-session pool (seed 20261130, 480 seconds, the same window grid the training run used).

The label, when you have one, is the attention level at the last sample of the window.

A finished recording is aligned with the same forward-and-backward filters as the coupling reference, so the grid has no filter delay. The live path uses the hub's rolling history. Those filters are the short linear-phase set, and the grid ends about half a second behind the newest packet. In both cases the network itself only sees the 30 seconds that end at the prediction.

## How a prediction is classed

Two splits are shown.

The high/low split compares each prediction with a median. On a recording that has true labels, accuracy uses the median of the true attention: a value is high when it is at or above that median. That is the split the training run reported. On a recording with no labels, and on the live stream, the line on the plot is the median of the predictions, because there is no other median. Live, that median is the median of the predictions so far, not of predictions that have not arrived.

The thirds split the predictions into a low third, a middle third, and a high third, using the tertiles of the predicted values. On a recording the tertiles are taken over the whole session. Live, each new point is classed from the predictions up to and including itself. The bottom and top thirds are marked as the confident extremes. The middle third is drawn faded. In the training run the middle of the range was the unreliable zone, and the extremes were where the network was most often right.

When the recording has an `attention.csv`, four accuracies are reported:

| Accuracy | What is counted | Simulated held-out result |
| --- | --- | --- |
| Median split | Both the truth and the prediction are high or low at the median of the true attention | about 79 percent |
| Three-way thirds | The true values are split into thirds of the truth, the predictions into thirds of the predictions, and the labels are compared | about 67 percent |
| Extreme thirds only | The same comparison, kept only where the prediction is in the bottom or top third | about 90 percent |
| Both in the extreme thirds | Kept only where the prediction and the truth are both in an extreme third | about 95 percent |

Those four numbers are from the simulated held-out sessions. They are not a claim about a person.

## How to run it

In the live view, the analytics row under the traces has an Attention panel. Turn on **Predict attention**. After 30 seconds the trace updates about once a second, coloured by the thirds, with a dashed line at the running median. The panel says that the weights were trained on simulated data.

**Open recording** scores a finished session instead of the live stream. The session needs `breathing.csv`, `eeg.csv`, and either `pupil_diameter.csv` or a Pupil Capture `pupil_positions.csv`. **Use live stream** goes back to the hub. **Load weights** points the panel at a checkpoint you trained yourself.

From the command line, after a session:

```bash
python -m sniff_sync.attention predict recordings/P01
```

That writes `recordings/P01/attention_prediction.csv` with the time, the prediction, the third, whether that third is a confident extreme, and whether the prediction is above the median. If `attention.csv` is present the four accuracies are printed.

If the pupil file is still on Pupil Capture's clock, pass `--pupil-offset` as the offset the hub printed at startup (pupil time minus Unix time).

## How to retrain on real labels

Put one label file in each session directory, named `attention.csv`:

```csv
unix_time,attention
1700000000.000000,0.20
1700000000.500000,0.80
```

`attention` is the level you want the model to learn, from 0 (a lapse) to 1 (on task). The rows can be at any rate. They are lined up with the 10 hertz grid, and the target of a window is the label at its last sample. A whole experiment folder can be passed at once; each child directory that contains `breathing.csv` is one session.

```bash
python -m sniff_sync.attention train \
  --recordings recordings/P01 recordings/P02 \
  --output recordings/attention_real.pt
```

With two or more sessions, the last portion is held out as whole sessions and used only to decide when to stop. With one session, the last fifth of the windows is held out. Those windows still overlap the training windows by most of their 30 seconds, so a single session is only a check that training runs. Channel scaling is computed on the training windows and saved in the checkpoint. Early stopping watches the correlation, inside each validation session, between the prediction and the label.

Load that file from the panel with **Load weights**, or pass `--weights recordings/attention_real.pt` to `predict`. The note stored in the file changes from the simulated-data warning to a note that the weights came from labelled recordings.

To train on the simulator instead, which is the same generator the shipped weights were scaled against:

```bash
python -m sniff_sync.attention train \
  --simulated --sessions 8 --seconds 120 \
  --output /tmp/attention_sim.pt
```

The shipped weights used 80 sessions of 480 seconds. Eight sessions of 120 seconds is a short run to see that training works. `--null` holds coupling and phase noise at their session means, so attention no longer affects the traces; a network trained that way should not track the label.

## The caveat

In the 2018 coupled-oscillator model used here, the hidden attention level does not change the amplitude of breathing, pupil diameter, or the two envelopes. It scales the coupling between the oscillators, and it also scales the phase-noise intensity: about 0.10 radians per square-root second when attention is high, and about 0.50 when attention is low. A network can therefore track the label by noticing how rough or how tightly locked a window is, without ever reading a physiological attention signal.

That route is an artefact of the simulator. On a real recording it may be absent, weaker, or different. The chance-level score on the null simulation, where coupling and phase noise are held constant, shows that the network is using the modulation. It does not show that the same modulation exists in a person. Real-data performance is unknown until the model is retrained on labelled recordings, and even then it is only as good as those labels.

The slow attention series in the original training pool was produced by a helper that was not in the uploaded experiment files. The generator in this package is a logistic transform of a one-minute Ornstein–Uhlenbeck process plus a per-session offset. It has the same job: a slow level in (0, 1) that does not set the amplitude of the traces. The observed signals, the coupling, the phase noise, the seeds, and the window grid follow the training run. The channel scaling stored with the weights is the scaling this generator produces on that pool.
