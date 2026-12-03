"""Run the trained model on knee_signals.csv written by analyze_knee_pair.m.
    python predict_knee_csv.py knee_signals.csv
Writes gait_predictions.csv (one row per 6 s window) for the app teammate."""
import sys, numpy as np, pandas as pd, torch
from train_gru import GaitGRU
from gait_synth import WIN, FS, CLASSES

WALK_START = 6.0                                # same as walkStart in the MATLAB script
path = sys.argv[1] if len(sys.argv) > 1 else "knee_signals.csv"
df = pd.read_csv(path)
df = df[df["tt"] >= WALK_START].reset_index(drop=True)
if len(df) < WIN:
    sys.exit(f"Need at least {WIN / FS:.0f} s of walking; found {len(df) / FS:.1f} s.")

model = GaitGRU()
model.load_state_dict(torch.load("gait_gru.pt", map_location="cpu"))
model.eval()

rows = []
for s in range(0, len(df) - WIN + 1, FS):       # slide 6 s windows in 1 s steps
    w = df.iloc[s:s + WIN]
    knee = w["knee"].to_numpy()
    vel = w["kneeVel"].to_numpy()
    thigh = w["thThigh"].to_numpy() - w["thThigh"].mean()
    x = np.stack([knee / 60, vel / 300, thigh / 30], axis=1).astype(np.float32)
    with torch.no_grad():
        p = torch.softmax(model(torch.tensor(x)[None]), dim=1)[0].numpy()
    rows.append({"t_start_s": float(w["tt"].iloc[0]), **{c: float(v) for c, v in zip(CLASSES, p)}})

out = pd.DataFrame(rows)
out.to_csv("gait_predictions.csv", index=False)
mean = out[CLASSES].mean()
print("Average probability across windows:")
print(mean.round(3).to_string())
print(f"\nMost likely pattern: {mean.idxmax()}  ({mean.max():.0%})")
print("Movement-pattern screening only. This is not a medical diagnosis.")
