"""Supplementary figure: Sensitivity to pressure-correction noise factor.

Uses Welch spectra (nfft=512, Hann, 50% overlap) and compares Onadetes
pressure-derived parameters with CIEM for noise factors 1, 10, 65, and 150.
"""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).parent.parent))
import wave_functions as wf

SPECTRAL_METHOD, NFFT, OVERLAP = "welch", 512, 0.5
NOISE_FACTORS = (1,10,65,150)
SEGMENT_LEN, SEGMENT_STEP = 1024, 512  # 256 s at 4 Hz; 50% overlap
F_MIN, F_MAX = 0.05, 1
from itertools import cycle

color_cycle = cycle(["#d73027", "#4575b4", "#1a9850", "#7b3294", "#fdae61"])

COLORS = {nf: next(color_cycle) for nf in NOISE_FACTORS}

# Section 1: Configure the Welch estimator and sensitivity factors.
current_folder= Path('.')

def spectrum(signal, dt, depth_correction, noise_factor):
    """Task 2.1 fixed spectral-estimation configuration."""
    return wf.calculate_wave_spectrum(
        signal, dt, wf.TOTAL_DEPTH, wf.SENSOR_DEPTH, resolution=1,
        Tmin=0.5, Tmax=20.0, spectral_method=SPECTRAL_METHOD,
        depth_correction=depth_correction, fcut_method="correction",
        tail_method="steady", nfft=NFFT, overlap=OVERLAP, hmin=0.1,
        noise_factor=noise_factor, window="hann")


def parameters(freq, psd, df):
    return wf.calculate_wave_parameters(freq, psd, df, f_min=F_MIN, f_max=F_MAX)


def metrics(onadetes_values, ciem_values):
    o, c = np.asarray(onadetes_values, float), np.asarray(ciem_values, float)
    valid = np.isfinite(o) & np.isfinite(c)
    o, c = o[valid], c[valid]
    rmse = np.sqrt(np.mean((o - c) ** 2))
    return dict(bias=np.mean(o - c), rmse=rmse,
                re=100 * np.mean(np.abs(o - c) / c) if np.mean(c) else np.nan,
                r=np.corrcoef(o, c)[0, 1] if len(o) > 2 and np.std(o) and np.std(c) else np.nan)


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path.name}")


# Section 2: Load the CIEM record and calculate burst-level estimates.
data_file = Path('../Data/Onadetes_CIEM_40Hz.txt')
if not data_file.exists():
    raise FileNotFoundError(f"Data file not found: {data_file}")
headers, data, dt = wf.load_ciem_data(data_file, target_fs=4.0)
onadetes, ciem = data[:, 1:4], data[:, 4:7]
starts = np.arange(0, len(data) - SEGMENT_LEN + 1, SEGMENT_STEP)
bursts_per_run = len(starts)


# CIEM is independent of noise factor, so estimate it once per burst.
ciem_results = {p: [] for p in ("hm0", "tp", "tm02")}
results = {nf: {p: [] for p in ("hm0", "tp", "tm02", "f_cut")} for nf in NOISE_FACTORS}
for run in range(3):
    for start in starts:
        ona_segment = onadetes[start:start + SEGMENT_LEN, run]
        ciem_segment = ciem[start:start + SEGMENT_LEN, run]
        ciem_psd, freq, df, _ = spectrum(ciem_segment, dt, False, NOISE_FACTORS[0])

        for nf in NOISE_FACTORS:
            ona_psd, freq, df, f_cut = spectrum(ona_segment, dt, True, nf)

            hm0, tp, _, tm02 = parameters(freq, ona_psd, df)
            if np.isfinite(hm0):
                for key, value in zip(("hm0", "tp", "tm02"), (hm0, tp, tm02)):
                    results[nf][key].append(value)
                results[nf]["f_cut"].append(f_cut)

                hm0, tp, _, tm02 = parameters(freq, ciem_psd, df)
        if np.isfinite(hm0):
            for key, value in zip(("hm0", "tp", "tm02"), (hm0, tp, tm02)):
                ciem_results[key].append(value)




# Section 3: Print numerical metrics and export the comparison workbook.
summary = {nf: {p: metrics(results[nf][p], ciem_results[p]) for p in ("hm0", "tp", "tm02")}
           for nf in NOISE_FACTORS}
comparison_rows = []
print(f"{'Noise factor':<13} | {'Parameter':<9} | {'CIEM mean':<10} | {'Ona mean':<10} | {'Bias':<9} | {'RMSE':<9} | {'SI (%)':<8} | r")
print("-" * 95)
for nf in NOISE_FACTORS:
    for p, label in (("hm0", "Hm0"), ("tp", "Tp"), ("tm02", "Tm02")):
        stat = summary[nf][p]
        comparison_rows.append([
            nf, label, np.mean(ciem_results[p]), np.mean(results[nf][p]),
            stat["bias"], stat["rmse"], stat["re"], stat["r"],
        ])
        print(f"{nf:<13} | {label:<9} | {np.mean(ciem_results[p]):<10.4f} | {np.mean(results[nf][p]):<10.4f} | "
              f"{stat['bias']:<+9.4f} | {stat['rmse']:<9.4f} | {stat['re']:<8.2f} | {stat['r']:.4f}")

comparison_workbook = Workbook()
comparison_sheet = comparison_workbook.active
comparison_sheet.append(["Noise factor", "Parameter", "CIEM mean", "Ona mean", "Bias", "RMSE", "SI (%)", "r"])
for row in comparison_rows:
    comparison_sheet.append(row)
    for cell in comparison_sheet[comparison_sheet.max_row][2:]:
        cell.number_format = "0.000"
comparison_workbook.save(current_folder /"figures" /"SI2_T2_fcut_corection_method_evaluation.xlsx")

# Section 4: Plot spectra and selected cutoffs for the central experiment.
ona_full, ciem_full = onadetes[:, 1], ciem[:, 1]
ciem_psd, freq, _, _ = spectrum(ciem_full, dt, False, 1)
raw_psd, _, _, _ = spectrum(ona_full, dt, False, 1)
corrected, cutoffs = {}, {}
for nf in NOISE_FACTORS:
    corrected[nf], _, _, cutoffs[nf] = spectrum(ona_full, dt, True, nf)

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
ax = axes[0]
ax.plot(freq, ciem_psd, "k-", lw=2, label="CIEM surface elevation")
ax.plot(freq, raw_psd, color="0.5", ls="--", lw=1.4, label="Onadetes bottom pressure")
ax.set(title="(a) Input spectra", xlim=(F_MIN, 1.2), ylim=(0, None), xlabel="Frequency (Hz)", ylabel="Variance density (m²/Hz)")
ax.grid(True, ls="--", alpha=.5); ax.legend()
ax = axes[1]
ax.plot(freq, ciem_psd, "k-", lw=2, label="CIEM estimate")
for nf in NOISE_FACTORS:
    ax.plot(freq, corrected[nf], color=COLORS[nf], lw=1.5, label=f"Factor {nf} ($f_c$={cutoffs[nf]:.3f} Hz)")
    ax.axvline(cutoffs[nf], color=COLORS[nf], ls=":", lw=1)
ax.set(title="(b) Corrected spectra and cutoff", xlim=(F_MIN, 1.2), ylim=(0, None), xlabel="Frequency (Hz)", ylabel="Variance density (m²/Hz)")
ax.grid(True, ls="--", alpha=.5); ax.legend(fontsize=8)
ax = axes[2]
ax.plot(freq, ciem_psd, "k--", lw=1.6, label="CIEM estimate")
for nf in NOISE_FACTORS:
    ax.plot(freq, corrected[nf], color=COLORS[nf], lw=1.6, label=f"Factor {nf}")
ax.set(title="(c) Primary wave band", xlim=(F_MIN, F_MAX), ylim=(0, None), xlabel="Frequency (Hz)", ylabel="Variance density (m²/Hz)")
ax.grid(True, ls="--", alpha=.5); ax.legend(fontsize=8)
savefig(fig,current_folder /"figures" / "SI2_3_noise_factor_spectra.png")

# Section 5: Plot Hm0, Tp, and Tm02 across sliding burst windows.
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(14, 10))
x = np.arange(len(ciem_results["hm0"]))
for ax, (p, ylabel) in zip(axes, (("hm0", "$H_{m0}$ (m)"), ("tp", "$T_p$ (s)"), ("tm02", "$T_{m02}$ (s)"))):
    ax.plot(x, ciem_results[p], "k-o", lw=2, ms=4, label="CIEM estimate")
    for nf in NOISE_FACTORS:
        ax.plot(x, results[nf][p], color=COLORS[nf], marker="s", lw=1.3, ms=3.5, label=f"Onadetes, factor {nf}")
    for boundary in (bursts_per_run - .5, 2 * bursts_per_run - .5):
        ax.axvline(boundary, color="0.2", ls="--", lw=1)
    ax.set_ylabel(ylabel); ax.grid(True, ls="--", alpha=.5)
axes[0].set_title("Wave-parameter sensitivity to correction-method noise factor")
axes[0].legend(loc="best", ncol=3, fontsize=9)
axes[-1].set_xlabel("Burst window index (256 s; 50 % overlap)")
savefig(fig, current_folder /"figures" / "SI2_3_noise_factor_timeseries.png")

# Section 6: Plot CIEM-versus-Onadetes scatter plots by noise factor.
fig, axes = plt.subplots(len(NOISE_FACTORS), 3, figsize=(15, 17))
for row, nf in enumerate(NOISE_FACTORS):
    for col, (p, label) in enumerate((("hm0", "$H_{m0}$ (m)"), ("tp", "$T_p$ (s)"), ("tm02", "$T_{m02}$ (s)"))):
        ax = axes[row, col]
        c, o = np.asarray(ciem_results[p]), np.asarray(results[nf][p])
        valid = np.isfinite(c) & np.isfinite(o); c, o = c[valid], o[valid]
        lower, upper = min(c.min(), o.min()), max(c.max(), o.max())
        padding = max(.08 * (upper - lower), .02); lower, upper = lower - padding, upper + padding
        ax.plot((lower, upper), (lower, upper), "k--", lw=1.2, label="1:1")
        ax.scatter(c, o, color=COLORS[nf], edgecolor="black", s=45, alpha=.8)
        stat = summary[nf][p]
        ax.set(xlim=(lower, upper), ylim=(lower, upper), xlabel=f"CIEM {label}", ylabel=f"Onadetes {label}",
               title=f"Factor {nf}: RMSE={stat['rmse']:.3f},\n bias={stat['bias']:+.3f}, r={stat['r']:.3f}")
        ax.grid(True, ls="--", alpha=.5)
savefig(fig,current_folder /"figures" / "SI2_3_noise_factor_scatter.png")
