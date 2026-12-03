"""Convert knee_signals.csv (from analyze_knee_pair.m) into all_cycles.csv for the dashboard:
one row per stride, 101 knee angles (0% to 100% of the cycle).

    python convert_to_cycles.py knee_signals.csv
    python convert_to_cycles.py knee_signals.csv --align peak --plain --plot

Strides are found the same way as in analyze_knee_pair.m: swing-flexion peaks with findpeaks
(prominence 20 deg, spacing 0.6 s) after the first 6 s. One stride = peak to next peak.

--align heel (default): shifts each cycle so it starts near heel strike, assuming the swing
    peak sits at 72% of the gait cycle (Table 1 of the manuscript: about 74%; simulator: 71%).
    This is an APPROXIMATION of a heel-strike cut. Use it when the dashboard baseline is in
    percent of gait cycle from heel strike.
--align peak: leaves the cycle starting at the swing peak (exactly what the MATLAB script cuts).
The patient cycles and the baseline cycles must be cut the same way.
Needs: numpy, pandas, scipy (matplotlib only for --plot)."""
import argparse, sys
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

N_POINTS = 101


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", default="knee_signals.csv")
    ap.add_argument("-o", "--output", default="all_cycles.csv")
    ap.add_argument("--align", choices=["heel", "peak"], default="heel")
    ap.add_argument("--peak-phase", type=float, default=0.72, help="swing-peak position in the cycle for --align heel")
    ap.add_argument("--walk-start", type=float, default=6.0, help="seconds after the stomp where walking begins")
    ap.add_argument("--prominence", type=float, default=20.0)
    ap.add_argument("--min-distance", type=float, default=0.6, help="minimum seconds between peaks")
    ap.add_argument("--min-stride", type=float, default=0.6)
    ap.add_argument("--max-stride", type=float, default=2.5)
    ap.add_argument("--min-range", type=float, default=15.0, help="drop strides whose knee range is below this (deg)")
    ap.add_argument("--plain", action="store_true", help="write only the numbers: no header, no extra columns")
    ap.add_argument("--plot", action="store_true", help="show the mean curve and +/-2 SD band")
    a = ap.parse_args()

    df = pd.read_csv(a.input)
    if not {"tt", "knee"} <= set(df.columns):
        sys.exit(f"{a.input} needs columns 'tt' and 'knee'. Found: {list(df.columns)}")
    df = df.dropna(subset=["tt", "knee"])
    t = df["tt"].to_numpy(float)
    k = df["knee"].to_numpy(float)
    fs = 1.0 / np.median(np.diff(t))

    walk = t >= a.walk_start
    if walk.sum() < 3 * fs:
        sys.exit(f"Less than 3 s of data after {a.walk_start} s. Check --walk-start and the recording length.")
    pk, _ = find_peaks(k[walk], prominence=a.prominence, distance=max(1, int(round(a.min_distance * fs))))
    tp = t[walk][pk]
    if len(tp) < 4:
        sys.exit(f"Only {len(tp)} flexion peaks found (need at least 4 for 3 strides). "
                 "Try a lower --prominence or check the knee angle sign (flexSign) in analyze_knee_pair.m.")

    rows, drops = [], {"stride time": 0, "recording edge": 0, "low range": 0}
    for i in range(len(tp) - 1):
        T = tp[i + 1] - tp[i]
        if not (a.min_stride <= T <= a.max_stride):
            drops["stride time"] += 1
            continue
        start = tp[i] - a.peak_phase * T if a.align == "heel" else tp[i]
        if start < t[0] or start + T > t[-1]:
            drops["recording edge"] += 1
            continue
        y = np.interp(start + T * np.linspace(0, 1, N_POINTS), t, k)
        if y.max() - y.min() < a.min_range:
            drops["low range"] += 1
            continue
        rows.append((start, T, y))

    if not rows:
        sys.exit("No strides survived the checks: " + str(drops))
    Y = np.vstack([r[2] for r in rows])

    if a.plain:
        np.savetxt(a.output, Y, delimiter=",", fmt="%.3f")
    else:
        out = pd.DataFrame(Y, columns=[f"p{j}" for j in range(N_POINTS)])
        out.insert(0, "stride_time_s", [round(r[1], 3) for r in rows])
        out.insert(0, "t_start_s", [round(r[0], 3) for r in rows])
        out.insert(0, "cycle", range(1, len(rows) + 1))
        out.to_csv(a.output, index=False)

    mean = Y.mean(axis=0)
    ipk = int(np.argmax(mean))
    print(f"Sampling rate {fs:.1f} Hz | peaks {len(tp)} | strides kept {len(rows)} of {len(tp) - 1}")
    if any(drops.values()):
        print("Dropped:", ", ".join(f"{n} {c}" for n, c in drops.items() if c))
    print(f"Mean cycle: peak {mean[ipk]:.1f} deg at {ipk}% of the cycle, "
          f"stride time {np.mean([r[1] for r in rows]):.2f} s")
    if a.align == "heel" and not 60 <= ipk <= 85:
        print("WARNING: the mean swing peak is not near 72% of the cycle, so the heel-strike "
              "alignment may be off. Check the knee angle sign and the recording.")
    print(f"Wrote {a.output}: {Y.shape[0]} rows x {Y.shape[1]} angles"
          + (" (numbers only)" if a.plain else ""))

    if a.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            sys.exit("--plot needs matplotlib:  python -m pip install matplotlib")
        x = np.arange(N_POINTS)
        plt.fill_between(x, mean - 2 * Y.std(axis=0), mean + 2 * Y.std(axis=0), alpha=.2, label="mean +/- 2 SD")
        plt.plot(x, mean, label="mean of strides")
        plt.xlabel("% of cycle"); plt.ylabel("knee flexion (deg)"); plt.legend(); plt.grid(True)
        plt.show()


if __name__ == "__main__":
    main()
