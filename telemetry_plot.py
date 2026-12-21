"""Plot Racer2D laps: python telemetry_plot.py [file1.csv file2.csv ...]  (default: the last two laps)."""
import csv, glob, os, sys
import matplotlib.pyplot as plt

files = sys.argv[1:] or sorted(glob.glob(os.path.join(os.path.expanduser("~"), "racer2d_telemetry", "*.csv")))[-2:]
if not files: sys.exit("No laps yet: finish a lap in the game first.")
channels = ["speed_kmh", "throttle", "brake", "long_g", "lat_g", "slip_rear"]
fig, axes = plt.subplots(len(channels), 1, sharex=True, figsize=(12, 10))
for name in files:
    with open(name) as f: rows = list(csv.DictReader(f))
    t = [float(r["time_s"]) for r in rows]
    for ax, ch in zip(axes, channels):
        ax.plot(t, [float(r[ch]) for r in rows], label=os.path.basename(name), linewidth=1)
        ax.set_ylabel(ch)
axes[0].legend(); axes[-1].set_xlabel("lap time (s)"); plt.tight_layout(); plt.show()
