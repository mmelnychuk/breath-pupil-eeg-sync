# Attention from breathing, pupil diameter, and electroencephalography

The live window can draw a predicted attention level. 0 is a lapse and 1 is on task. The network is a short convolution followed by a gated recurrent unit. It was trained on simulated sessions, not on a person. The panel says so, and it keeps saying so until the weights are replaced with a model trained on labelled recordings.

## What it reads

Each prediction is one 30-second window, ending at that moment, on a 10 hertz grid (300 samples). The next prediction is one second later. A window never reads a sample from after its last time.

The four traces are:

* Breathing, the nasal-pressure signal.
* Pupil diameter, in millimetres.
* The delta envelope, 1 to 4 hertz.
* The alpha envelope, 8 to 12 hertz.

Delta and alpha are the two envelopes the rest of this suite already computes from the frontal electrodes AF3, AF4, F3 and F4. They are not two raw electrodes. In the simulator they are generated as envelopes directly, because the simulator has no scalp signal.

Inside each window every trace has a straight line removed. The sine and cosine of its Hilbert phase are then added. The phase is computed from that window only, after the window is reflected at both ends to soften the edge. That makes 12 channels. Each channel is divided by the standard deviation of the same channel on the training sessions. The mean is not subtracted.

On a saved session the envelopes are the post-session reference, filtered forward and backward. On the live stream they are the causal filters the aligned window already uses. Either way the grid is 10 hertz.

## High, low, and the middle third

Two splits are drawn on the predictions.

The median split calls a prediction high when it is at or above the median, and low otherwise. On a recording the median is taken over that recording. On the live stream, each new prediction is compared with the median of the predictions made so far, including itself.

The thirds split uses the one-third and two-thirds quantiles. Below the lower quantile is the low third. At or above the upper quantile is the high third. Between them is the middle third. The low third and the high third are the confident extremes. The middle third is the unreliable zone, and it is drawn in grey. On a recording the quantiles cover the whole recording. On the live stream each prediction is classed from the predictions so far, and a later prediction does not recolour an earlier one.

## Scores when the recording is labelled

If the session has `attention.csv` (columns `unix_time` and `attention`, with 0 a lapse and 1 on task), four accuracies are reported.

* Median-split accuracy. Both the true attention and the prediction are called high when they are at or above the median of the true attention.
* Three-way accuracy. The third of the prediction, among the predictions, is compared with the third of the true attention, among the true values.
* Extreme-third accuracy. That same comparison, only where the true attention is in the low or the high third.
* Both-extremes accuracy. The comparison where the prediction and the true attention are both in an extreme third.

On simulated held-out sessions those four numbers were 79%, 67%, 90% and 95%. A live stream has no true attention, so it is not scored.

## Try it

Install PyTorch, which the rest of the suite does not need:

```bash
pip install -e '.[attention]'
```

In the live window, switch on **Predict attention** in the analytics strip under the coupling panel. After 30 seconds the trace starts. **Load recording** scores a saved session (`breathing.csv`, `eeg.csv`, and `pupil_diameter.csv` or a Pupil Capture `pupil_positions.csv`). **Follow live** returns to the stream.

From a shell:

```bash
python -m sniff_sync.attention predict recordings/P01
python -m sniff_sync.attention predict recordings/P01 --output recordings/P01/attention_prediction.csv
```

## Train again

The weights shipped with the package are the published run: 80 simulated sessions, seed 20261130, 480 seconds each. The file that was kept from that run held the network weights and the epoch they came from, and not the twelve channel scales. Those scales were recomputed from the same training pool and saved beside the weights. As a check, three new four-minute sessions from this simulator were scored with those weights. The correlation with the hidden attention was about 0.84 to 0.88, in the same range as the published held-out result of 0.81. That says the recomputed scales are consistent with the weights. It does not say anything about a real recording.

The slow attention waveform in the simulator here is the one this package uses for a new simulated run. It is a logistic of two slow sinusoids. The oscillator equations, the amplitudes, and the phase-noise rule match the training experiment.

Simulated training, short enough to try:

```bash
python -m sniff_sync.attention train --simulated --sessions 8 --validation-sessions 2 --duration 120 --output attention_retrained.pt
```

The published length is `--sessions 80 --validation-sessions 8 --duration 480`.

Real recordings need `attention.csv` next to the other session files. With several recordings the last one is held out for early stopping. Pass `--validation` to choose the held-out directories yourself. With one recording, the last fifth of its windows is held out.

```bash
python -m sniff_sync.attention train --recording recordings/P01 --recording recordings/P02 --output attention_retrained.pt
```

Early stopping watches the correlation on the held-out windows, waits at least five epochs, and stops after seven epochs without an improvement, up to 30 epochs. The saved weights are the best of those epochs, and the channel scales are computed from the training windows only.

The live window does not pick up a new file on its own. Save it as `attention_model.pt` inside the session directory, or set `SNIFF_SYNC_ATTENTION_CHECKPOINT` to the file. The panel then reads that file's `trained_on` field. A model trained on recordings is labelled as such. Anything else, including the weights shipped here, is labelled as trained on simulated data.

## The simulator's attention is not a person's

In the simulator, attention does not change how large the traces are. It scales the coupling between the three oscillators, and it scales the phase noise: about 0.10 radians per square-root second when attention is high, and about 0.50 when attention is low. A network can look accurate on these sessions by noticing that a window is rough or loosely locked. A real recording does not offer that shortcut in the same way. Until the model is trained on labelled recordings, the number on the plot is a transfer from the simulator, and its error on real data is unknown.
