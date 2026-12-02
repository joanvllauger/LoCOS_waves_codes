"""Supplementary figure: Compare spectral estimators using CIEM records.

The script compares Onadetes pressure-derived spectra with CIEM surface
elevation spectra using direct FFT and Welch estimates. It also compares
calculated wave parameters across the active spectral methods.

Authors: Onadetes / LoCOS-Wave Project
Date: 2026-09-23
"""

from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import math
from openpyxl import Workbook

from importlib import reload
FONT_SIZE=14
plt.rcParams.update({"font.size": FONT_SIZE})
import sys
sys.path.insert(0, r"../")

import wave_functions as wf
reload(wf)
# ==============================================================================
# Section 1: Load CIEM records and configure spectral estimation.
# ==============================================================================

data_file = "../Data/Onadetes_CIEM_40Hz.txt"

headers, data, dt = wf.load_ciem_data(data_file, target_fs=4.0)
time = data[:, 0]
onadetes = data[:, 1:4]
ciem = data[:, 4:7]

n_samples = len(data)
duration_s = n_samples * dt
print(f"Records loaded: {n_samples} samples at 4 Hz (~{duration_s/60:.1f} minutes)")
print(f"Series available: {headers[1:4]} (Onadetes) vs. {headers[4:7]} (CIEM)")

def spectrum(signal, method, nfft, depth_correction, window="boxcar", Tmin=0.5):
    return wf.calculate_wave_spectrum(
        signal, dt, wf.TOTAL_DEPTH, wf.SENSOR_DEPTH, resolution=1e-3,
        Tmin=Tmin, Tmax=20.0, spectral_method=method,
        depth_correction=depth_correction, fcut_method="correction",
        tail_method="cutoff", nfft=nfft, overlap=0.5, hmin=0.1,
        noise_factor=5, window=window)

# --------------------------------------------------------------------------
# Section 2: Calculate full-record direct FFT and Welch spectra.
# --------------------------------------------------------------------------
series_idx = 1  # Use series 2 (Run 160725_3, the central standard TMA run)
series_name = headers[1 + series_idx]
ciem_name = headers[4 + series_idx]

ona_full = onadetes[:, series_idx]
ciem_full = ciem[:, series_idx]

# Direct FFT spectra use the configured 2,048-sample transform.
psd_ona_raw_fft, f_fft,  df_fft,fc = spectrum(ona_full, "fft", 2048, False, "hann")
psd_ciem_fft, _,  _,_ = spectrum(ciem_full, "fft", 2048, False, "hann")

# Welch spectra use a 512-sample window and 50% overlap.
psd_ona_raw_w512, f_w512,  df_w512,fc = spectrum(ona_full, "welch", 512, False)
psd_ciem_w512,_,  _,_ = spectrum(ciem_full, "welch", 512, False)

# Welch spectra use a 256-sample window and 50% overlap.
psd_ona_raw_w256,f_w256,  df_w256,fc = spectrum(ona_full, "welch", 256, False)
psd_ciem_w256,_,  _,_ = spectrum(ciem_full, "welch", 256, False)

# Reconstruct surface elevation spectra through the shared library function.
psd_ona_corr_fft,f_fft,  _   ,_= spectrum(ona_full, "fft", 2048, True, "hann")
psd_ona_corr_w512,f_w512,  _ ,fc_w512= spectrum(ona_full, "welch", 512, True)
psd_ona_corr_w256,f_w256,  _ ,fc= spectrum(ona_full, "welch", 256, True)
# The gain plotted below is recovered from the two library results, avoiding a
# second implementation of the pressure-transfer calculation in this script.
Kp_w512 = np.sqrt(np.divide(
    psd_ona_raw_w512, psd_ona_corr_w512,
    out=np.ones_like(psd_ona_raw_w512), where=psd_ona_corr_w512 > 0))

# --------------------------------------------------------------------------
# Section 3: Evaluate overlapping 1,024-sample bursts for each method.
# --------------------------------------------------------------------------
segment_len = 1024       # 256 s burst window
segment_step = 512       # 50% burst overlap
starts = np.arange(0, n_samples - segment_len + 1, segment_step)
n_bursts = len(starts)

print(f"\nEvaluating {n_bursts} sliding burst windows (1024 samples / 256 s each) across all 3 series...")

results = {
    "fft_raw": {"hm0_ona": [], "hm0_ciem": [], "tp_ona": [], "tp_ciem": [], "tm02_ona": [], "tm02_ciem": [], "f_cut":[]},
    "fft_hann": {"hm0_ona": [], "hm0_ciem": [], "tp_ona": [], "tp_ciem": [], "tm02_ona": [], "tm02_ciem": [], "f_cut":[]},
    "welch_512": {"hm0_ona": [], "hm0_ciem": [], "tp_ona": [], "tp_ciem": [], "tm02_ona": [], "tm02_ciem": [], "f_cut":[]},
    "welch_256": {"hm0_ona": [], "hm0_ciem": [], "tp_ona": [], "tp_ciem": [], "tm02_ona": [], "tm02_ciem": [], "f_cut":[]},
}

# Active upper frequency for wave-parameter calculation: 0.5 Hz.
fc_baseline = 0.50

for s_idx in range(3):
    ona_s = onadetes[:, s_idx]
    ciem_s = ciem[:, s_idx]

    for st in starts:
        seg_ona = ona_s[st:st + segment_len]
        seg_ciem = ciem_s[st:st + segment_len]

        # 1. FFT Raw (Boxcar)
        p_ona1, f1,  df1, fc = spectrum(seg_ona, "fft", segment_len, True)
        p_ciem1, _,  _,_ = spectrum(seg_ciem, "fft", segment_len, False)
        hm0_o1, tp_o1, _, tm02_o1 = wf.calculate_wave_parameters(f1, p_ona1, df1, f_min=0.05, f_max=fc_baseline)
        hm0_c1, tp_c1, _, tm02_c1 = wf.calculate_wave_parameters(f1, p_ciem1, df1, f_min=0.05, f_max=fc_baseline)
        results["fft_raw"]["hm0_ona"].append(hm0_o1)
        results["fft_raw"]["hm0_ciem"].append(hm0_c1)
        results["fft_raw"]["tp_ona"].append(tp_o1)
        results["fft_raw"]["tp_ciem"].append(tp_c1)
        results["fft_raw"]["tm02_ona"].append(tm02_o1)
        results["fft_raw"]["tm02_ciem"].append(tm02_c1)
        results["fft_raw"]["f_cut"].append(fc)

        # 2. FFT Hann windowed
        p_ona2,f2,  df2,fc = spectrum(seg_ona, "fft", segment_len, True, "hann")
        p_ciem2,_,  _,_ = spectrum(seg_ciem, "fft", segment_len, False, "hann")
        hm0_o2, tp_o2, _, tm02_o2 = wf.calculate_wave_parameters(f2, p_ona2, df2, f_min=0.05, f_max=fc_baseline)
        hm0_c2, tp_c2, _, tm02_c2 = wf.calculate_wave_parameters(f2, p_ciem2, df2, f_min=0.05, f_max=fc_baseline)
        results["fft_hann"]["hm0_ona"].append(hm0_o2)
        results["fft_hann"]["hm0_ciem"].append(hm0_c2)
        results["fft_hann"]["tp_ona"].append(tp_o2)
        results["fft_hann"]["tp_ciem"].append(tp_c2)
        results["fft_hann"]["tm02_ona"].append(tm02_o2)
        results["fft_hann"]["tm02_ciem"].append(tm02_c2)
        results["fft_hann"]["f_cut"].append(fc)

        # 3. Welch L=512 (3 segments of 512, 50% overlap)
        p_ona3,f3,  df3,fc = spectrum(seg_ona, "welch", 512, True)
        p_ciem3,_,  _,_ = spectrum(seg_ciem, "welch", 512, False)
        hm0_o3, tp_o3, _, tm02_o3 = wf.calculate_wave_parameters(f3, p_ona3, df3, f_min=0.05, f_max=fc_baseline)
        hm0_c3, tp_c3, _, tm02_c3 = wf.calculate_wave_parameters(f3, p_ciem3, df3, f_min=0.05, f_max=fc_baseline)
        results["welch_512"]["hm0_ona"].append(hm0_o3)
        results["welch_512"]["hm0_ciem"].append(hm0_c3)
        results["welch_512"]["tp_ona"].append(tp_o3)
        results["welch_512"]["tp_ciem"].append(tp_c3)
        results["welch_512"]["tm02_ona"].append(tm02_o3)
        results["welch_512"]["tm02_ciem"].append(tm02_c3)
        results["welch_512"]["f_cut"].append(fc)

        # 4. Welch L=256 (7 segments of 256, 50% overlap)
        p_ona4,f4,  df4,fc = spectrum(seg_ona, "welch", 256, True)
        p_ciem4,_,  _,_ = spectrum(seg_ciem, "welch", 256, False)
        hm0_o4, tp_o4, _, tm02_o4 = wf.calculate_wave_parameters(f4, p_ona4, df4, f_min=0.05, f_max=fc_baseline)
        hm0_c4, tp_c4, _, tm02_c4 = wf.calculate_wave_parameters(f4, p_ciem4, df4, f_min=0.05, f_max=fc_baseline)
        results["welch_256"]["hm0_ona"].append(hm0_o4)
        results["welch_256"]["hm0_ciem"].append(hm0_c4)
        results["welch_256"]["tp_ona"].append(tp_o4)
        results["welch_256"]["tp_ciem"].append(tp_c4)
        results["welch_256"]["tm02_ona"].append(tm02_o4)
        results["welch_256"]["tm02_ciem"].append(tm02_c4)
        results["welch_256"]["f_cut"].append(fc)


# --------------------------------------------------------------------------
# Section 4: Print comparison metrics and export the summary workbook.
# --------------------------------------------------------------------------
print("\n" + "=" * 90)
print(f"{'Spectral Method':<22} | {'Param':<5} | {'CIEM Mean':<9} | {'Ona Mean':<9} | {'Bias':<8} | {'RMSE':<8} | {'RE (%)':<7} | {'r':<6}")
print("=" * 90)

method_labels = {
    "fft_raw": "Direct FFT (Boxcar, N=1024)",
    "fft_hann": "Direct FFT (Hann, N=1024)",
    "welch_512": "Welch (L=512, 50% ovl)",
    "welch_256": "Welch (L=256, 50% ovl)",
}

summary_stats = {}
comparison_rows = []

for m_key, m_label in method_labels.items():
    res = results[m_key]
    summary_stats[m_key] = {}
    for param, unit in [("hm0", "m"), ("tp", "s"), ("tm02", "s")]:
        o = np.array(res[f"{param}_ona"])
        c = np.array(res[f"{param}_ciem"])
        valid = np.isfinite(o) & np.isfinite(c)
        o = o[valid]
        c = c[valid]

        bias = np.mean(o - c)
        rmse = np.sqrt(np.mean((o - c)**2))
        si = (rmse / np.mean(c)) * 100.0 if np.mean(c) > 0 else np.nan
        r = np.corrcoef(o, c)[0, 1] if len(o) > 2 else np.nan
        rel_err=np.mean(np.abs(o-c)/c)
        summary_stats[m_key][param] = {"bias": bias, "rmse": rmse, "si": rel_err*100, "r": r}
        p_upper = param.upper() if param != "hm0" else "Hm0"
        comparison_rows.append([
            m_label, p_upper, np.mean(c), np.mean(o), bias, rmse, rel_err*100, r,
        ])
        print(f"{m_label:<22} | {p_upper:<5} | {np.mean(c):<9.4f} | {np.mean(o):<9.4f} | {bias:<+8.4f} | {rmse:<8.4f} | {si:<7.2f} | {r:<6.4f}")
    print("-" * 90)

comparison_workbook_path = Path("figures/SI2_T1_spectral_method.xlsx")
comparison_workbook = Workbook()
comparison_sheet = comparison_workbook.active
comparison_sheet.append(["Spectral Method", "Param", "CIEM Mean", "Ona Mean", "Bias", "RMSE", "SI (%)", "r"])
for row in comparison_rows:
    comparison_sheet.append(row)
    for cell in comparison_sheet[comparison_sheet.max_row][2:]:
        cell.number_format = "0.000"
comparison_workbook.save(comparison_workbook_path)

# --------------------------------------------------------------------------
# Section 5: Generate spectra, time-series, and parameter-scatter figures.
# --------------------------------------------------------------------------
print("\nGenerating and saving publication-ready figures...")

# Figure panel: Compare input and reconstructed spectra and cutoff behavior.
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Panel (a): Compare CIEM surface elevation with raw Onadetes pressure.
ax = axes[0, 0]
ax.plot(f_w512, psd_ciem_w512, "k-", lw=1.8, label="CIEM Surface Elevation (Truth)")
ax.plot(f_w512, psd_ona_raw_w512, "b--", lw=1.4, label="Onadetes Raw Bottom Pressure (Uncorrected)")
ax.set_xlim(0.0, 1.2)
ax.set_ylim(bottom=0.0)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Variance Density ($m^2 / Hz$)")
ax.set_title("(a) Pressure Attenuation at Bed ($h=2.77$ m, $z=-2.75$ m)")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="upper right")

# Panel (b): Compare unconstrained and cutoff-limited reconstructions.
ax = axes[0, 1]
ax.plot(f_w512, psd_ciem_w512, "k-", lw=1.8, label="CIEM Surface Truth")
ax.plot(f_w512, psd_ona_corr_w512, "r-", lw=1.4, label="Onadetes Inverted ($S_{pp} / K_p^2$)")
ax.axvline(0.50, color="gray", linestyle=":", lw=1.5, label=f"Baseline Cutoff ($f_c = {fc_w512}$ Hz)")
ax.set_xlim(0.0, 1.2)
ax.set_ylim(0.0, max(np.max(psd_ciem_w512) * 1.5, 0.4))
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Variance Density ($m^2 / Hz$)")
ax.set_title("(b) Unconstrained Inverse Transfer Function Explosion")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="upper right")

# Panel (c): Compare FFT and Welch spectra in the primary wave band.
ax = axes[1, 0]
ax.plot(f_fft, psd_ciem_fft, color="gray", alpha=0.6, lw=1.0, label="CIEM FFT (Truth)")
ax.plot(f_fft, psd_ona_corr_fft, color="orange", alpha=0.7, lw=1.0, label="Onadetes FFT (N=2048, $\\nu=2$)")
ax.plot(f_w512, psd_ciem_w512, "k-", lw=2.0, label="CIEM Welch (Truth)")
ax.plot(f_w512, psd_ona_corr_w512, "b-", lw=1.8, label="Onadetes Welch ($L=512, \\nu \\approx 34$)")
ax.set_xlim(0.05, 0.60)
ax.set_ylim(0.0, max(np.max(psd_ciem_w512) * 1.25, 0.35))
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Variance Density ($m^2 / Hz$)")
ax.set_title("(c) Spectral Estimators in Primary Wave Band (0.05 - 0.60 Hz)")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="upper right")

# Panel (d): Show the pressure-transfer power gain.
ax = axes[1, 1]
ax.plot(f_w512, 1.0 / (Kp_w512**2), "m-", lw=2.0, label="$1 / K_p^2(f)$ (Power Gain)")
ax.axvline(0.50, color="gray", linestyle=":", lw=1.5, label=f"$f_c = {fc_w512}$ Hz")
ax.set_yscale("log")
ax.set_xlim(0.0, 1.2)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Gain Factor $1 / K_p^2$ (Log scale)")
ax.set_title("(d) Exponential Amplification of High-Frequency Noise")
ax.grid(True, which="both", linestyle="--", alpha=0.6)
ax.legend(loc="upper left")

def safe_savefig(fig_obj, target_path, dpi=300):
    target_path = Path(target_path)
    import time, shutil
    for attempt in range(5):
        try:
            fig_obj.savefig(target_path, dpi=dpi)
            return
        except OSError:
            time.sleep(0.3)
    tmp = target_path.with_name(f"tmp_{target_path.name}")
    fig_obj.savefig(tmp, dpi=dpi)
    shutil.move(str(tmp), str(target_path))

plt.tight_layout()
fig1_path = Path(__file__).parent / "T1_1_spectra_comparison.png"
safe_savefig(fig, fig1_path, dpi=300)
plt.close(fig)
print(f"Saved: {fig1_path.name}")

# Figure panel: Compare wave-parameter estimates across sliding bursts.
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(14, 10))
x_indices = np.arange(len(results["welch_512"]["hm0_ciem"]))
bursts_per_run = len(starts)

exp_boundaries = [bursts_per_run - 0.5, 2 * bursts_per_run - 0.5]
exp_labels = [
    (0.5 * (bursts_per_run - 1), "Experiment 160725_2"),
    (bursts_per_run + 0.5 * (bursts_per_run - 1), "Experiment 160725_3"),
    (2 * bursts_per_run + 0.5 * (bursts_per_run - 1), "Experiment 160725_4"),
]

# Subplot 1: Hm0
ax = axes[0]
ax.plot(x_indices, results["welch_512"]["hm0_ciem"], "k-o", lw=2.0, ms=5, label="CIEM Acoustic Truth")
ax.plot(x_indices, results["welch_512"]["hm0_ona"], "b-s", lw=1.6, ms=5, label="Onadetes Welch ($L=512$, $\\nu \\approx 5.8$)")
ax.plot(x_indices, results["welch_256"]["hm0_ona"], "g-.d", lw=1.4, ms=4, label="Onadetes Welch ($L=256$, $\\nu \\approx 13.4$)")
ax.plot(x_indices, results["fft_raw"]["hm0_ona"], "r:^", lw=1.2, ms=4, label="Onadetes Direct FFT ($N=1024$, $\\nu=2$)")
ax.set_ylabel("$H_{m0}$ (m)", fontsize=11)
ax.set_title("Wave Parameter Evolution across Sliding Burst Windows (1024 samples / 256 s each)", fontsize=FONT_SIZE, pad=22)
ax.set_ylim(0.20, 0.62)
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="lower right", ncol=4, framealpha=0.9)

# Add experiment separation vertical lines & background shading
for ax in axes:
    ax.set_xlim(-0.5, len(x_indices) - 0.5)
    for b in exp_boundaries:
        ax.axvline(b, color="black", linestyle="--", lw=1.6, alpha=0.75, zorder=2)
    ax.axvspan(-0.5, exp_boundaries[0], color="#f4f6f9", alpha=0.6, zorder=0)
    ax.axvspan(exp_boundaries[0], exp_boundaries[1], color="#ffffff", alpha=0.6, zorder=0)
    ax.axvspan(exp_boundaries[1], len(x_indices) - 0.5, color="#f4f6f9", alpha=0.6, zorder=0)

# Add experiment labels to top axis
for x_pos, label_text in exp_labels:
    axes[0].text(x_pos, 0.585, label_text, ha="center", va="center",
                    fontsize=FONT_SIZE, fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", facecolor="#e8eef5", edgecolor="#6b8ba4", alpha=0.9))

# Subplot 2: Tp
ax = axes[1]
ax.plot(x_indices, results["welch_512"]["tp_ciem"], "k-o", lw=2.0, ms=5, label="CIEM Acoustic Truth")
ax.plot(x_indices, results["welch_512"]["tp_ona"], "b-s", lw=1.6, ms=5, label="Onadetes Welch ($L=512$)")
ax.plot(x_indices, results["welch_256"]["tp_ona"], "g-.d", lw=1.4, ms=4, label="Onadetes Welch ($L=256$)")
ax.plot(x_indices, results["fft_raw"]["tp_ona"], "r:^", lw=1.2, ms=4, label="Onadetes Direct FFT ($N=1024$)")
ax.set_ylabel("$T_p$ (s)", fontsize=FONT_SIZE)
ax.set_ylim(2.8, 4.8)
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="upper right", ncol=4, framealpha=0.9)

# Subplot 3: Tm02
ax = axes[2]
ax.plot(x_indices, results["welch_512"]["tm02_ciem"], "k-o", lw=2.0, ms=5, label="CIEM Acoustic Truth")
ax.plot(x_indices, results["welch_512"]["tm02_ona"], "b-s", lw=1.6, ms=5, label="Onadetes Welch ($L=512$)")
ax.plot(x_indices, results["welch_256"]["tm02_ona"], "g-.d", lw=1.4, ms=4, label="Onadetes Welch ($L=256$)")
ax.plot(x_indices, results["fft_raw"]["tm02_ona"], "r:^", lw=1.2, ms=4, label="Onadetes Direct FFT ($N=1024$)")
ax.set_xlabel("Burst Window Index (256 s each, 50% overlap)", fontsize=FONT_SIZE)
ax.set_ylabel("$T_{m02}$ (s)", fontsize=FONT_SIZE)
ax.set_ylim(2.5, 3.5)
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="lower right", ncol=4, framealpha=0.9)

plt.tight_layout()
fig2_path = Path(__file__).parent / "T1_1_timeseries_comparison.png"
safe_savefig(fig, fig2_path, dpi=300)
plt.close(fig)
print(f"Saved: {fig2_path.name}")

# Figure panel: Compare CIEM and Onadetes parameters for each active estimator.
methods_to_plot = [
    ("fft_raw", "Direct FFT (N=1024, Boxcar)", "red"),
    ("welch_512", "Welch (L=512, 50% overlap)", "blue"),
    ("welch_256", "Welch (L=256, 50% overlap)", "green"),
]

params_info = [
    ("hm0", "$H_{m0}$ (m)", 0.25, 0.60),
    ("tp", "$T_p$ (s)", 2.5, 4.8),
    ("tm02", "$T_{m02}$ (s)", 2.6, 3.5),
]

fig, axes = plt.subplots(3, 3, figsize=(16, 16))

for row_idx, (m_key, m_title, m_color) in enumerate(methods_to_plot):
    for col_idx, (p_id, p_label, lim_min, lim_max) in enumerate(params_info):
        ax = axes[row_idx, col_idx]
        c_vals = np.array(results[m_key][f"{p_id}_ciem"])
        o_vals = np.array(results[m_key][f"{p_id}_ona"])
        st = summary_stats[m_key][p_id]

        valid_mask = np.isfinite(c_vals) & np.isfinite(o_vals)
        c_clean = c_vals[valid_mask]
        o_clean = o_vals[valid_mask]

        ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", lw=1.2, label="1:1 Perfect Agreement")
        ax.scatter(c_clean, o_clean, color=m_color, edgecolors="black", s=50, alpha=0.75, zorder=3,
                    label=f"Onadetes ({m_key})")

        # Analytical Linear Regression
        if len(c_clean) > 2 and np.var(c_clean) > 1e-12:
            slope = np.cov(c_clean, o_clean)[0, 1] / np.var(c_clean)
            intercept = np.mean(o_clean) - slope * np.mean(c_clean)
            x_fit = np.linspace(lim_min, lim_max, 50)
            ax.plot(x_fit, slope * x_fit + intercept, "r-", lw=1.4,
                    label=f"Fit: y = {slope:.2f}x + {intercept:.2f}")

        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)
        ax.set_xlabel(f"CIEM's sensor {p_label}", fontsize=FONT_SIZE)
        ax.set_ylabel(f"LoCOS-Wave {p_label}", fontsize=FONT_SIZE)
        ax.set_title(f"[{m_title}]\n{p_label}: RMSE={st['rmse']:.3f},\n Bias={st['bias']:+.3f}, RE={st['si']:.1f}%, r={st['r']:.3f}",
                        fontsize=FONT_SIZE - 1 )
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper left", fontsize=FONT_SIZE-2)

plt.tight_layout()
fig3_path = Path("./figures/SI2_1_scatter_comparison.png")
safe_savefig(fig, fig3_path, dpi=300)
plt.close(fig)
print(f"Saved: {fig3_path.name}")



