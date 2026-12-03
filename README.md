# StrideSense

A prototype that tries to spot changes in how someone walks before they turn into knee problems. Two smartphones, strapped above and below the knee, act as simple motion sensors. MATLAB turns their readings into a knee-angle curve, and a machine-learning layer plus a healthy-baseline comparison flag walking that looks different from normal.

Built for the ACM at UC Davis Fall 2026 Hackathon (theme: "act before it happens").

> **This is a research prototype, not a medical device.** It flags movement that differs from a baseline. It does not diagnose anything. All results so far come from simulated data; no human recordings have been collected.

## How it works

```
phone (thigh) --\                                        /-> predict_knee_csv.py  -> class probabilities
                 > log_knee_sensor.m -> analyze_knee_pair.m -> knee_signals.csv
phone (shank) --/    (one per phone)     (sync, angle,                          \-> convert_to_cycles.py -> all_cycles.csv
                                          strides, features)                         (101-point strides for a dashboard)
```

1. **Log.** `log_knee_sensor.m` records the accelerometer and gyroscope (and magnetometer and orientation) through MATLAB Mobile at a 50 Hz target. Run it once per phone.
2. **Analyze.** `analyze_knee_pair.m` aligns the two recordings in time (cross-correlation plus stomp detection), estimates each segment's tilt with a complementary filter, and computes knee flexion as thigh minus shank. It detects strides and checks five gait measures against approximate textbook ranges.
3. **Classify.** A GRU network reads 6-second windows and gives probabilities for three patterns: normal, stiff knee and irregular gait. A conditional variational autoencoder (cVAE) generates extra labeled windows to supplement small training sets.
4. **Compare.** `convert_to_cycles.py` cuts the knee-angle signal into strides and resamples each to 101 points, for comparison against a healthy baseline band.

## Repository layout

```
matlab/        log_knee_sensor.m, analyze_knee_pair.m
python/        gait_synth.py        simulated gait windows (training data)
               train_gru.py         trains the GRU classifier
               cvae.py              conditional VAE (generative model)
               augment_and_retrain.py   tests whether generated data helps
               predict_knee_csv.py  classifies a knee_signals.csv
               convert_to_cycles.py knee_signals.csv -> 101-point stride rows
               baseline_check.py    random-forest sanity check
               check_setup.py       confirms the install works
simulator/     index.html           interactive leg simulator (open in a browser)
sample_data/   sample_knee_signals_normal.csv   simulated normal walk, same format as MATLAB output
requirements.txt
```

## Quick start

### Python (classifier, generative model, conversion)

Run these from the `python/` folder.

```
cd python
python -m pip install -r ../requirements.txt
python check_setup.py
python train_gru.py                      # makes gait_gru.pt (about 30-60 minutes on a laptop CPU)
python predict_knee_csv.py ../sample_data/sample_knee_signals_normal.csv
python convert_to_cycles.py ../sample_data/sample_knee_signals_normal.csv
python augment_and_retrain.py            # compares a small-data GRU with and without generated data
```

On Mac or Linux, use `python3`. `predict_knee_csv.py` needs `gait_gru.pt`, which `train_gru.py` creates and is not stored in the repo.

### MATLAB (two phones)

Requires MATLAB with the Signal Processing Toolbox, and MATLAB Mobile on each phone. A `mobiledev` object connects to one phone per MATLAB session, so use two sessions.

1. In `matlab/log_knee_sensor.m`, set `role` to `"thigh"` in one session and `"shank"` in the other. Keep `subjectID` and `trialName` the same.
2. Strap each phone to the outer leg, screen facing out, top edge toward the hip.
3. Start both scripts. Stand still for 3 s, stomp three times, then walk steadily.
4. Put both saved `.mat` files and `analyze_knee_pair.m` in one folder. Set `thighFile` and `shankFile` near the top of the script and run it.
5. Check the "Sync check" plot (the stomps should overlap). It writes `knee_signals.csv` and `knee_features.csv`.

### Simulator

Open `simulator/index.html` in a browser. Animate a leg with two virtual phones, change peak flexion, stride time, variability, noise and drift, and watch the five safe-zone checks update.

## Results so far (simulated data only)

| Experiment | Result |
|---|---|
| Random forest on hand-built features, 1,000 held-out simulated windows | 96.6% accuracy |
| GRU, 6,000 simulated training windows | 97.1% best validation accuracy |
| GRU trained on 90 windows only, 2,000 held-out windows | 61.9% |
| GRU trained on 90 windows + 3,000 cVAE-generated windows | 71.3% (one run) |

The classes (normal, stiff knee, irregular gait) are defined by our own simulator, so these numbers show that the software works as designed. They do not measure accuracy on real patients.

## Limitations

- No human data yet. The MATLAB scripts have not been validated on recorded trials.
- The safe-zone ranges are approximate textbook values, not clinical limits.
- The knee angle is a planar, hinge-only estimate from phone sensors, which have more error than research-grade sensors.
- The two phones run in separate MATLAB sessions, so their timing depends on the alignment step.

## Not in this repository yet

- The baseline-band dashboard
- The manuscript

## Team

Tavleen Kaur, Ananya Mahesh, David Ofulue, Jacob Rybkin. ACM at UC Davis, Fall 2026 Hackathon.

## AI assistance

Parts of the code (the MATLAB scripts, the Python machine-learning code and the simulator) were written with assistance from Claude (Anthropic).
