"""
Figure 1: Explanation of surface expectral reconstruction from bottom pressure pressure spectrum 

Authors: Onadetes / LoCOS-Wave Project
Date: 2026-09-23
"""

from pathlib import Path
import matplotlib
#matplotlib.use("Agg")  # Non-interactive backend for automated figure generation
import matplotlib.pyplot as plt
import numpy as np
import math

from importlib import reload

import sys
sys.path.insert(0, r"../")

import wave_functions as wf
reload(wf)
FONT_SIZE = 12
plt.rcParams.update({"font.size": FONT_SIZE})

save_folder=Path.cwd() / "figures" 

data_file = Path.cwd() / ".." / ".." / "Experiment CIEM-LIM 202507" / "Onadetes_CIEM_40Hz.txt"
if not data_file.exists():
    raise FileNotFoundError(f"Data file not found: {data_file}")

print("================================================================================")
print("Figure 1: Spectral Estimation Baseline - CIEM Flume Benchmark")
print("================================================================================")
print(f"Data file: {data_file.name}")
print(f"Flume depth: h = {wf.TOTAL_DEPTH:.3f} m, Sensor depth: z = -{wf.SENSOR_DEPTH:.3f} m")

headers, data, dt = wf.load_ciem_data(data_file, target_fs=4.0)
time = data[:, 0]
onadetes = data[:, 1:4]
ciem = data[:, 4:7]

nfft=512

n_samples = len(data)
duration_s = n_samples * dt
print(f"Records loaded: {n_samples} samples at 4 Hz (~{duration_s/60:.1f} minutes)")
print(f"Series available: {headers[1:4]} (Onadetes) vs. {headers[4:7]} (CIEM)")

def spectrum(signal, method, nfft, depth_correction,fcut_method="correction", window="boxcar", Tmin=0.5,noise_factor=65):
    return wf.calculate_wave_spectrum(
        signal, dt, wf.TOTAL_DEPTH, wf.SENSOR_DEPTH, resolution=1,
        Tmin=Tmin, Tmax=20.0, spectral_method=method,
        depth_correction=depth_correction, fcut_method=fcut_method,
        tail_method="steady", nfft=nfft, overlap=0.5, hmin=0.1,
        noise_factor=noise_factor, window=window)

# --------------------------------------------------------------------------
# A. Full-Record Spectra Comparison (FFT vs. Welch)
# --------------------------------------------------------------------------
series_idx = 1  # Use series 2 (Run 160725_3, the central standard TMA run)
series_name = headers[1 + series_idx]
ciem_name = headers[4 + series_idx]

n_ini=2000
n_fin=n_ini+1024

ona_full = onadetes[n_ini:n_fin, series_idx]
ciem_full = ciem[n_ini:n_fin, series_idx]

# 1. FFT on entire run (n_fft = 2048)
psd_ona_raw_fft, f_fft,  df_fft,fc = spectrum(ona_full, "fft", 1024, False, window="hann")
psd_ciem_fft, _,  _,_ = spectrum(ciem_full, "fft", 1024, False, "hann")


# 3. Welch (L=256, 50% overlap)
psd_ona_raw_w256,f_w256,  df_w256,fc = spectrum(ona_full, "welch", nfft, False)
psd_ciem_w256,_,  _,_ = spectrum(ciem_full, "welch", nfft, False)

# Reconstruct surface elevation spectra through the shared library function.
psd_ona_corr_fft,f_fft,  _   ,_= spectrum(ona_full, "fft", 1024, True, window="box")
psd_ona_corr_w256,f_w256,  _ ,fc_w256= spectrum(ona_full, "welch", nfft, True)
psd_ona_corr_nocut_w256,f_nocut_w256,  _ ,_= spectrum(ona_full, "welch", nfft, True,fcut_method=None)

# The gain plotted below is recovered from the two library results, avoiding a
# second implementation of the pressure-transfer calculation in this script.
Kp_w256 = np.sqrt(np.divide(
    psd_ona_raw_w256, psd_ona_corr_w256,
    out=np.ones_like(psd_ona_raw_w256), where=psd_ona_corr_w256 > 0))

# --------------------------------------------------------------------------
# D. Publication Figures Generation
# --------------------------------------------------------------------------
print("\nGenerating and saving publication-ready figures...")

# Figure 1: Spectra comparison & High-Frequency Divergence
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (a) CIEM Acoustic surface truth vs. Onadetes Raw Bottom Pressure
ax = axes[0, 0]
ax.plot(f_w256, psd_ciem_w256, "k-", lw=1.8, label="CIEM-AWG water surface elevation ($S_{\eta}$)")
ax.plot(f_w256, psd_ona_raw_w256, "b--", lw=1.4, label="LoCOS-W raw bottom pressure ($S_{p}$, uncorrected)")
ax.set_xlim(0.05, 1)
ax.set_ylim(0,np.max(psd_ciem_w256) * 1.1)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Variance Density ($m^2 / Hz$)")
ax.set_title("(a) CIEM-AWG vs. LoCOS-W bottom pressure spectra",loc="left")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="lower left")

# (b) Unconstrained Inversion Divergence
ax = axes[0, 1]
ax.plot(f_w256, psd_ciem_w256, "k-", lw=1.8, label="CIEM-AWG")
ax.plot(f_w256, psd_ona_corr_nocut_w256, "r-", lw=1.4, label="LoCOS-wave reconstructed ($K_p^2S_{p}$) without $f_{c}$")
ax.plot(f_w256, psd_ona_corr_w256, "b-", lw=1.4, label="LoCOS-wave reconstructed ($K_c^2S_{p}$) with $f_{c}$")
ax.axvline(fc_w256, color="gray", linestyle=":", lw=1.5, label=f"Cutoff-frequency ($f_c = {fc_w256}$ Hz)")
ax.set_xlim(0.05, 1)
ax.set_ylim(0,np.max(psd_ciem_w256) * 1.1)
ax.set_ylim(bottom=0.0)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Variance Density ($m^2 / Hz$)")
ax.set_title("(b) Unconstrained inversion vs. Cutoff-Constrained Inversion", loc="left")
ax.grid(True, linestyle="--", alpha=0.6)
#ax.legend(loc="upper right")

# (c) Spectra in the Wave Band: Direct FFT vs. Welch (Zoomed)
ax = axes[1, 0]
ax.plot(f_fft, psd_ciem_fft, color="gray", alpha=0.6, lw=1.0, label="CIEM-AWG FFT ")
ax.plot(f_fft, psd_ona_corr_fft, color="orange", alpha=0.7, lw=1.0, label="LoCOS-waveFFT (N=2048, $\\nu=2$)")
ax.plot(f_w256, psd_ciem_w256, "k-", lw=2.0, label=f"CIEM-AWG Welch ($L={nfft}, \\nu \\approx 5.8$)")
ax.plot(f_w256, psd_ona_corr_w256, "b-", lw=1.8, label=f"LoCOS-waveWelch ($L={nfft}, \\nu \\approx 5.8$)")
ax.set_xlim(0.05, 1)
ax.set_ylim(0.0, max(np.max(psd_ciem_w256) * 1.25, 0.35))
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Variance Density ($m^2 / Hz$)")
ax.set_title("(c) Welch vs direct FFT spectra", loc="left")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="lower left")

# (d) Inverse Attenuation Gain Factor 1 / Kp^2(f)
ax = axes[1, 1]
ax.plot(f_w256, 1.0 / (Kp_w256**2), "m-", lw=2.0, label="Corrected linear transfer function $K_c^2(f)$")
ax.axvline(fc_w256,color="gray", linestyle=":", lw=1.5, label=f"$f_c = {fc_w256}$ Hz")
ax.set_yscale("log")
ax.set_xlim(0.05, 1)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Gain Factor $K_c^2$ (Log scale)")
ax.set_title("(d) Constrained Linear Transfer Function $K^2_c$", loc="left")
ax.grid(True, which="both", linestyle="--", alpha=0.6)
#ax.legend(loc="lower right")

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
fig1_path = save_folder / "Fig2_spectra_comparison.png"
safe_savefig(fig, fig1_path, dpi=300)
plt.close(fig)
print(f"Saved: {fig1_path.name}")


# --------------------------------------------------------------------------
# D. Publication Figures Generation
# --------------------------------------------------------------------------
print("\nGenerating and saving publication-ready figures...")

# Figure 1: Spectra comparison & High-Frequency Divergence
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (a) CIEM Acoustic surface truth vs. Onadetes Raw Bottom Pressure
ax = axes[0, 0]
ax.semilogy(f_w256, psd_ciem_w256, "k-", lw=1.8, label="CIEM-AWG water surface elevation ($S_{\eta}$)")
ax.semilogy(f_w256, psd_ona_raw_w256, "b--", lw=1.4, label="LoCOS-W raw bottom pressure ($S_{p}$, uncorrected)")
ax.set_xlim(0.05, 1)
ax.set_ylim(0,np.max(psd_ciem_w256) * 1.1)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Variance Density ($m^2 / Hz$)")
ax.set_title("(a) CIEM-AWG vs. LoCOS-W bottom pressure spectra", loc="left")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="lower left")

# (b) Unconstrained Inversion Divergence
ax = axes[0, 1]
ax.semilogy(f_w256, psd_ciem_w256, "k-", lw=1.8, label="CIEM-AWG")
ax.semilogy(f_w256, psd_ona_corr_nocut_w256, "r-", lw=1.4, label="LoCOS-wave reconstructed ($K_p^2S_{p}$) without $f_{c}$")
ax.semilogy(f_w256, psd_ona_corr_w256, "b-", lw=1.4, label="LoCOS-wave reconstructed ($K_c^2S_{p}$) with $f_{c}$")
ax.axvline(fc_w256, color="gray", linestyle=":", lw=1.5, label=f"Cutoff ($f_c = {fc_w256}$ Hz)")
ax.set_xlim(0.05, 1)
ax.set_ylim(0,np.max(psd_ciem_w256) * 1.1)
ax.set_ylim(bottom=0.0)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Variance Density ($m^2 / Hz$)")
ax.set_title("(b) Unconstrained inversion vs. Cutoff-Constrained Inversion", loc="left")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="lower left")

# (c) Spectra in the Wave Band: Direct FFT vs. Welch (Zoomed)
ax = axes[1, 0]
ax.semilogy(f_fft, psd_ciem_fft, color="gray", alpha=0.6, lw=1.0, label="CIEM-AWG FFT (N=1024, $\\nu=2$)")
ax.semilogy(f_fft, psd_ona_corr_fft, color="orange", alpha=0.7, lw=1.0, label="LoCOS-wave FFT (N=1024, $\\nu=2$)")
ax.semilogy(f_w256, psd_ciem_w256, "k-", lw=2.0, label=f"CIEM-AWG Welch ($L={nfft}, \\nu \\approx 5.8$)")
ax.semilogy(f_w256, psd_ona_corr_w256, "b-", lw=1.8, label=f"LoCOS-wave Welch ($L={nfft}, \\nu \\approx 5.8$)")
ax.set_xlim(0.05, 1)
ax.set_ylim(0.0, max(np.max(psd_ciem_w256) * 1.25, 0.35))
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Variance Density ($m^2 / Hz$)")
ax.set_title("(c) Welch vs direct FFT spectra", loc="left")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend(loc="lower left")

# (d) Inverse Attenuation Gain Factor 1 / Kp^2(f)
ax = axes[1, 1]
ax.semilogy(f_w256, 1.0 / (Kp_w256**2), "m-", lw=2.0, label="$K_c^2(f)$")
ax.axvline(fc_w256,color="gray", linestyle=":", lw=1.5, label=f"$f_c = {fc_w256}$ Hz")
ax.set_yscale("log")
ax.set_xlim(0.05, 1)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Gain Factor $K_c^2$ (Log scale)")
ax.set_title("(d) Constrained Linear Transfer Function $K^2_c$", loc="left")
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
fig1_path = save_folder / "Fig2_spectra_comparison_log.png"
safe_savefig(fig, fig1_path, dpi=300)
plt.close(fig)
print(f"Saved: {fig1_path.name}")

