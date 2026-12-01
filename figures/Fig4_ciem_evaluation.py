"""Task 1.1: Spectral Estimation Baseline (FFT vs. Welch) for CIEM-LIM Experiment.

This script benchmarks different spectral estimation methods (Direct FFT vs.
Welch periodogram with varying segment lengths) to convert bottom pressure
measurements from the Onadetes wave gauge into sea surface elevation spectra.
Estimates of significant wave height (Hm0), peak period (Tp), and mean period
(Tm02) are systematically compared against the CIEM acoustic surface elevation
gauge (ground truth).

Authors: Onadetes / LoCOS-Wave Project
Date: 2026-09-23
"""

from pathlib import Path
import matplotlib
#matplotlib.use("Agg")  # Non-interactive backend for automated figure generation
import matplotlib.pyplot as plt
import numpy as np
import math
from openpyxl import Workbook
from openpyxl.worksheet.table import Table, TableStyleInfo

from importlib import reload

# Plot text size in points; increase/decrease this to scale all figure text.
FONT_SIZE = 14
plt.rcParams.update({"font.size": FONT_SIZE})
EXCEL_OUTPUT_FILE = "Table1_spectral_method_comparison.xlsx"


import sys
sys.path.insert(0, r"../")

import wave_functions as wf
reload(wf)
# ==============================================================================
# 4. Main Benchmark & Comparative Analysis
# ==============================================================================

"""Execute Task 1.1 spectral estimation benchmark."""
save_folder=Path.cwd() / "figures" 

data_file = Path.cwd() / ".." / ".." / "Experiment CIEM-LIM 202507" / "Onadetes_CIEM_40Hz.txt"
if not data_file.exists():
    raise FileNotFoundError(f"Data file not found: {data_file}")

print("================================================================================")
print("TASK 1.1: Spectral Estimation Baseline (FFT vs. Welch) - CIEM Flume Benchmark")
print("================================================================================")
print(f"Data file: {data_file.name}")
print(f"Flume depth: h = {wf.TOTAL_DEPTH:.3f} m, Sensor depth: z = -{wf.SENSOR_DEPTH:.3f} m")

headers, data, dt = wf.load_ciem_data(data_file, target_fs=4.0)
time = data[:, 0]
onadetes = data[:, 1:4]
ciem = data[:, 4:7]

n_samples = len(data)
duration_s = n_samples * dt
print(f"Records loaded: {n_samples} samples at 4 Hz (~{duration_s/60:.1f} minutes)")
print(f"Series available: {headers[1:4]} (LoCOS-Wave) vs. {headers[4:7]} (Acoustic)")

def spectrum(signal, method, nfft, depth_correction,fcut_method="correction", window="boxcar", Tmin=0.5,noise_factor=65):
    return wf.calculate_wave_spectrum(
        signal, dt, wf.TOTAL_DEPTH, wf.SENSOR_DEPTH, resolution=1,
        Tmin=Tmin, Tmax=20.0, spectral_method=method,
        depth_correction=depth_correction, fcut_method=fcut_method,
        tail_method="steady", nfft=nfft, overlap=0.5, hmin=0.1,
        noise_factor=noise_factor, window=window)

# --------------------------------------------------------------------------
# B. Segment-by-Segment Evaluation (Matching Arduino 1024-sample Burst Size)
# --------------------------------------------------------------------------
segment_len = 1024       # 256 s burst window
segment_step = 512       # 50% burst overlap
starts = np.arange(0, n_samples - segment_len + 1, segment_step)
n_bursts = len(starts)

print(f"\nEvaluating {n_bursts} sliding burst windows (1024 samples / 256 s each) across all 3 series...")

results = {
    "welch_256": {"hm0_ona": [], "hm0_ciem": [], "tp_ona": [], "tp_ciem": [], "tm02_ona": [], "tm02_ciem": [], "f_cut":[]}
}

# High-frequency cutoff baseline for Task 1.1: 0.5 Hz (T = 2 s)
fc_baseline = 1

for s_idx in range(3):
    aux=np.where(~np.isnan(onadetes[:, s_idx]))[0]
    ona_s = onadetes[aux, s_idx]

    ciem_s = ciem[aux, s_idx]

    for ii,st in enumerate(starts):
        if (st + segment_len)<=len(ona_s):
            seg_ona = ona_s[st:st + segment_len]
            seg_ciem = ciem_s[st:st + segment_len]


            # 4. Welch L=256 (7 segments of 256, 50% overlap)
            p_ona4,f4,  df4,fc = spectrum(seg_ona, "welch", 512, True)
            p_ciem4,_,  _,_ = spectrum(seg_ciem, "welch", 512, False)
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
# C. Statistical Performance Metrics
# --------------------------------------------------------------------------
print("\n" + "=" * 90)

method_labels = {
    "welch_256": "Welch (L=256, 50% ovl)",
}

summary_stats = {}
excel_rows = []

def excel_number(value):
    value = float(value)
    return value if np.isfinite(value) else None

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
        excel_rows.append([
            m_label, p_upper, excel_number(np.mean(c)), excel_number(np.mean(o)),
            excel_number(bias), excel_number(rmse), excel_number(rel_err*100), excel_number(r),
        ])

excel_path = save_folder / EXCEL_OUTPUT_FILE
excel_path.parent.mkdir(parents=True, exist_ok=True)
workbook = Workbook()
worksheet = workbook.active
worksheet.title = "Performance Metrics"
worksheet.append([
    "Spectral Method", "Param", "Acoustic Mean", "LoCOS-Wave Mean",
    "Bias", "RMSE", "Rel. Err. (%)", "r",
])
for row in excel_rows:
    worksheet.append(row)

table = Table(displayName="SpectralMetrics", ref=f"A1:H{worksheet.max_row}")
table.tableStyleInfo = TableStyleInfo(
    name="TableStyleMedium2",
    showFirstColumn=False,
    showLastColumn=False,
    showRowStripes=True,
    showColumnStripes=False,
)
worksheet.add_table(table)
for column_cells in worksheet.iter_cols(min_col=3, max_col=8, min_row=2):
    for cell in column_cells:
        cell.number_format = "0.0000"
for column_cells in worksheet.columns:
    column_letter = column_cells[0].column_letter
    worksheet.column_dimensions[column_letter].width = max(
        len(str(cell.value)) for cell in column_cells
    ) + 2
workbook.save(excel_path)
print(f"Saved performance metrics to: {excel_path}")

# --------------------------------------------------------------------------
# D. Publication Figures Generation
# --------------------------------------------------------------------------
print("\nGenerating and saving publication-ready figures...")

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


# Figure 2: Time Series Evolution over Sliding Bursts with Experiment Separation
#fig, axes = plt.subplots(3, 1, sharex=True, figsize=(14, 10))

params_info = [
    ("hm0", "$H_{m0}$ (m)", 0.4, 0.62),
    ("tp", "$T_p$ (s)", 2.8, 4.2),
    ("tm02", "$T_{m02}$ (s)", 2.5, 3),
]

fig, axes = plt.subplots(
    3, 2,
    figsize=(15, 12),
    gridspec_kw={'width_ratios': [3, 1]}
)
x_indices = np.arange(len(results["welch_256"]["hm0_ciem"]))
bursts_per_run = len(starts)

exp_boundaries = [bursts_per_run - 0.5, 2 * bursts_per_run - 0.5]
exp_labels = [
    (0.5 * (bursts_per_run - 1), "1st serie"),
    (bursts_per_run + 0.5 * (bursts_per_run - 1), "2nd serie"),
    (2 * bursts_per_run + 0.5 * (bursts_per_run - 1), "3rd serie"),
]

# Subplot 1: Hm0
ax = axes[0,0]
#ax.plot(x_indices, results["welch_512"]["hm0_ciem"], "k-o", lw=2.0, ms=5, label="CIEM Acoustic Truth")
#ax.plot(x_indices, results["welch_512"]["hm0_ona"], "b-s", lw=1.6, ms=5, label="Onadetes Welch ($L=512$, $\\nu \\approx 5.8$)")
ax.plot(x_indices, results["welch_256"]["hm0_ciem"],  "k-o", lw=2.0, ms=5, label="LIM's Acoustic sensor")
ax.plot(x_indices, results["welch_256"]["hm0_ona"], "b-.d", lw=1.4, ms=4, label="LoCOS-wave")
ax.axhline(y=0.45,color='g',linestyle='-',linewidth=1.5,label='$H_m=0.45 m$')
ax.set_ylabel("$H_{m0}$ (m)", fontsize=1.1 * FONT_SIZE)
ax.set_title("Wave Parameter Evolution across Sliding Burst Windows (1024 samples / 256 s each)", fontsize=1.2 * FONT_SIZE, pad=22)
(_, _, lim_min, lim_max)=params_info[0]
ax.set_ylim(lim_min, lim_max)
ax.grid(True, linestyle="--", alpha=0.6)
#ax.legend(loc="lower right", framealpha=0.9)
fig.legend(
    loc='upper left',
    bbox_to_anchor=(0.07, 0.68),
    ncol=3)

# Add experiment separation vertical lines & background shading
for ax in axes[:,0]:
    ax.set_xlim(-0.5, len(x_indices) - 0.5)
    for b in exp_boundaries:
        ax.axvline(b, color="black", linestyle="--", lw=1.6, alpha=0.75, zorder=2)
    ax.axvspan(-0.5, exp_boundaries[0], color="#f4f6f9", alpha=0.6, zorder=0)
    ax.axvspan(exp_boundaries[0], exp_boundaries[1], color="#ffffff", alpha=0.6, zorder=0)
    ax.axvspan(exp_boundaries[1], len(x_indices) - 0.5, color="#f4f6f9", alpha=0.6, zorder=0)

# Add experiment labels to top axis
for x_pos, label_text in exp_labels:
    axes[0,0].text(x_pos, 0.585, label_text, ha="center", va="center",
                    fontsize=1.1 * FONT_SIZE, fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", facecolor="#e8eef5", edgecolor="#6b8ba4", alpha=0.9))

# Subplot 2: Tp
ax = axes[1,0]
#ax.plot(x_indices, results["welch_512"]["tp_ciem"], "k-o", lw=2.0, ms=5, label="CIEM Acoustic Truth")
#ax.plot(x_indices, results["welch_512"]["tp_ona"], "b-s", lw=1.6, ms=5, label="Onadetes Welch ($L=512$)")
ax.plot(x_indices, results["welch_256"]["tp_ciem"],  "k-o", lw=2.0, ms=5, label="CIEM Acoustic Truth")
ax.plot(x_indices, results["welch_256"]["tp_ona"], "b-.d", lw=1.4, ms=4, label="Onadetes Welch ($L=256$)")
ax.axhline(y=3.67,color='g',linestyle='-',linewidth=1.5,label='$T_p=3.67 s$')
ax.set_ylabel("$T_p$ (s)", fontsize=1.1 * FONT_SIZE)
(_, _, lim_min, lim_max)=params_info[1]
ax.set_ylim(lim_min, lim_max)
ax.grid(True, linestyle="--", alpha=0.6)
#ax.legend(loc="upper right", framealpha=0.9)

# Subplot 3: Tm02
ax = axes[2,0]
#ax.plot(x_indices, results["welch_512"]["tm02_ciem"], "k-o", lw=2.0, ms=5, label="CIEM Acoustic Truth")
#ax.plot(x_indices, results["welch_512"]["tm02_ona"], "b-s", lw=1.6, ms=5, label="Onadetes Welch ($L=512$)")
ax.plot(x_indices, results["welch_256"]["tm02_ciem"],  "k-o", lw=2.0, ms=5, label="CIEM Acoustic Truth")
ax.plot(x_indices, results["welch_256"]["tm02_ona"], "b-.d", lw=1.4, ms=4, label="Onadetes Welch ($L=256$)")
ax.set_xlabel("Burst Window Index (256 s each, 50% overlap)", fontsize=1.1 * FONT_SIZE)
ax.set_ylabel("$T_{m02}$ (s)", fontsize=1.1 * FONT_SIZE)
(_, _, lim_min, lim_max)=params_info[2]
ax.set_ylim(lim_min, lim_max)
ax.grid(True, linestyle="--", alpha=0.6)
#ax.legend(loc="lower right",  framealpha=0.9)


#plt.tight_layout()
#fig2_path = save_folder / "Fig2a_timeseries_comparison.png"
#safe_savefig(fig, fig2_path, dpi=300)
#plt.close(fig)
#print(f"Saved: {fig2_path.name}")

# Figure 3: Comprehensive Multi-Method Scatter Plots (3x3 Grid: FFT, Welch L=512, Welch L=256)
methods_to_plot = [

    ("welch_256", "Welch (L=256, 50% overlap)", "blue"),
]




#fig, axes = plt.subplots(3, 2, figsize=(8, 16))

for col_idx, (m_key, m_title, m_color) in enumerate(methods_to_plot):
    for row_idx, (p_id, p_label, lim_min, lim_max) in enumerate(params_info):
        ax = axes[row_idx, col_idx+1]
        c_vals = np.array(results[m_key][f"{p_id}_ciem"])
        o_vals = np.array(results[m_key][f"{p_id}_ona"])
        st = summary_stats[m_key][p_id]

        if row_idx==0:
            ax.scatter(0.45, 0.45, color='g', edgecolors="black", s=100,label='$H_m=0.45 m$')
        elif row_idx==1:
            ax.scatter(3.67, 3.67, color='g', edgecolors="black", s=100,label='$T_p=3.67 s$')
            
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
        ax.set_xlabel(f"LIM's acoustic sensor {p_label}", fontsize=FONT_SIZE)
        ax.set_ylabel(f"LoCOS-wave {p_label}", fontsize=FONT_SIZE)
        if row_idx==555:
            ax.set_title(f"[{m_title}]\n{p_label}: RMSE={st['rmse']:.3f},\nBias={st['bias']:+.3f}, RE={st['si']:.1f}%, r={st['r']:.3f}",
                                        fontsize=1.05 * FONT_SIZE)
        else:
            ax.set_title(f"{p_label}: RMSE={st['rmse']:.3f},\nBias={st['bias']:+.3f}, RE={st['si']:.1f}%, r={st['r']:.3f}",
                            fontsize=1.05 * FONT_SIZE)
        ax.grid(True, linestyle="--", alpha=0.6)
        handles, labels = ax.get_legend_handles_labels()
        if row_idx<=1:
            ax.legend(
                [handles[0], handles[3]],
                [labels[0], labels[3]],
                loc="upper left",
                fontsize=0.9 * FONT_SIZE
            )
        else:
            ax.legend(
                            [handles[2]],
                            [labels[2]],
                            loc="upper left", fontsize=0.9 * FONT_SIZE
                        )


plt.tight_layout()
fig3_path = save_folder / "Fig4_v2_scatter_comparison.png"
safe_savefig(fig, fig3_path, dpi=300)
plt.close(fig)
print(f"Saved: {fig3_path.name}")

print("\nTask 1.1 execution completed successfully.")
print("================================================================================")


