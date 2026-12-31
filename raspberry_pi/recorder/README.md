# Raspberry Pi recorder, stage 1

This folder is a small standalone recorder for a Raspberry Pi. It is not a mode of the existing capture suite. Stage 1 records simulated signals only. It does not open a serial breathing sensor, an Emotiv EPOC headset, or a General Purpose Input Output pin.

The program uses one clock on one machine: Unix time from `time.time()`, in seconds. It does not use the graphical interface, pyqtgraph, PySide6, ZeroMQ, or Pupil Capture.

## What stage 1 does

1. Wait for a button press.
2. On the first press, create a session folder named from the start time and begin recording.
3. Write breathing, electroencephalography, and gyroscope samples until the next press.
4. On the second press, stop every source and close every file, flushing the files to disk.

There are no event markers in this stage. Control-C and a termination signal also stop a running session and close the files.

The button in this stage is simulated. Press Enter in the terminal, or call `press()` from a test. The place where a later physical button would be wired, for example with gpiozero, is marked in `button.py`. gpiozero does not need to be installed now.

Each source sits behind a small common interface (`open`, `read`, `close`) so a real serial breathing reader and a real EPOC reader can replace the simulated ones later. Those real readers are not written yet.

Breathing and the headset run on separate threads, so one stream does not wait for the other. Samples are written as they arrive. Python flushes every row, and the files are forced to disk about once a second, so a power loss should lose at most about a second of samples.

## How to run it

From the repository root:

```bash
python3 -m raspberry_pi.recorder --output recordings
```

Press Enter to start. Press Enter again to stop. The session folder is created under `recordings`.

The recorder uses only the Python standard library. Python 3.9 or newer is enough. It does not need the packages that the capture suite uses for the live view.

Automated tests:

```bash
python3 -m unittest tests.test_recorder
```

The existing suite tests still run with:

```bash
python3 -m unittest discover -s tests
```

## Simulated sources

| Stream | Rate | What is invented |
| --- | --- | --- |
| Breathing | 20 samples per second | Nasal pressure as a slow sine, in the same pascal column `getSniffs.py` writes. Twenty samples per second is the rate that script gets from the Sniff Logic sensor over Universal Serial Bus serial. |
| Electroencephalography | 128 samples per second | The original Emotiv EPOC fourteen channels: AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4. Values use the same numeric scale the suite stores after the decoder multiplies each 14-bit level by 0.5151515151. |
| Gyroscope | 128 samples per second | The EPOC two-axis motion sensor, saved apart from `eeg.csv`. |

The suite simulator uses 32 electroencephalography samples per second. This recorder uses 128, which is the original EPOC rate.

## File formats

Each session folder contains four files.

`breathing.csv` uses the suite columns `Unix Time`, `Nasal Pressure`, `Trigger`, and `trigger_id`. Unix Time is seconds, written with six decimal places. Nasal Pressure is written with six decimal places. Trigger and trigger_id stay empty, because this stage writes no markers. `sniff_sync.check`, `sniff_sync.reference`, and `sniff_sync.nlid` can read these columns. Those tools still expect pupil files and, in the case of `check.py`, matching trigger rows. A stage 1 session does not contain those.

`eeg.csv` uses the suite columns `unix_time`, `kind`, `label`, `trigger_id`, `counter`, then the fourteen channel names. Sample rows have `kind` set to `sample`. Channel values are written with three decimal places. There are no trigger rows in this stage.

`gyro.csv` is separate so that `eeg.csv` keeps exactly the suite format. Its columns are `unix_time`, `gyro_x`, and `gyro_y`.

`session.json` is a JavaScript Object Notation file. It stores the start and stop Unix times, the three sample rates, that the sources were simulated, the software version, and the git commit when git can report it.

The session folder name is the start time in Coordinated Universal Time, for example `20261231T135600123456Z`.

## What is still untested

- Real Sniff Logic serial breathing hardware
- A real original Emotiv EPOC headset, including decryption, dropped packets, and gyroscope decoding
- A real Raspberry Pi, including processor speed, storage speed, and whether 128 electroencephalography samples per second keep up
- A real General Purpose Input Output button
- Power loss, battery power, and clean shutdown on the Pi
- Heat during a long recording
- The vendored emokit gyroscope decoder, which currently returns a constant rather than the headset bytes

A run on an ordinary computer, or under processor emulation, is not Raspberry Pi performance.
