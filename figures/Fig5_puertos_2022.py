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
#%%
from pathlib import Path
import matplotlib
#matplotlib.use("Agg")  # Non-interactive backend for automated figure generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
import matplotlib.dates as mdates
from importlib import reload
from datetime import datetime, timedelta 
from openpyxl import Workbook
from openpyxl.worksheet.table import Table, TableStyleInfo



import sys
sys.path.insert(0, r"../")

import wave_functions as wf
reload(wf)
DEPTH=3.9
FONT_SIZE = 14
EXCEL_OUTPUT_FILE = "Table2a_port2022.xlsx"
simar_file='../../Experiment Port de Palma 20221027 - 20221121/27380_57962_1813100008_WAVE_20221010065353_20230212075353.csv'

plt.rcParams.update({"font.size": FONT_SIZE})

def spectrum(signal,dt=0.25,depth_correction=True,wall_correction=False,wall_dist=0,noise_factor=65):
    return wf.calculate_wave_spectrum(
        signal, dt, DEPTH, DEPTH, resolution=1,
        Tmin=1, Tmax=20.0,  
        tail_method='steady', nfft=512, overlap=0.5, hmin=0.1,
        depth_correction=depth_correction,
        wall_correction=wall_correction,
        wall_dist=wall_dist,
        noise_factor=noise_factor)


# Read the CSV file
df = pd.read_csv(
    simar_file,
    sep='\t',
    skiprows=1,
    na_values=-9999.9
)

# Extract each column into a different variable
time_simar = pd.to_datetime(df.iloc[:, 0], format='%Y %m %d %H')

hs = df.iloc[:, 1]          # Significant wave height (m)
tm = df.iloc[:, 2]          # Mean period (s)
tp = df.iloc[:, 3]          # Peak period (s)
dir_mean = df.iloc[:, 4]    # Mean wave direction (degrees)

hs_wind = df.iloc[:, 5]     # Wind sea significant wave height (m)
dir_wind = df.iloc[:, 6]    # Wind sea mean direction (degrees)

hs_swell1 = df.iloc[:, 7]   # First swell significant wave height (m)
tm_swell1 = df.iloc[:, 8]   # First swell mean period (s)
dir_swell1 = df.iloc[:, 9]  # First swell mean direction (degrees)

hs_swell2 = df.iloc[:, 10]  # Second swell significant wave height (m)
tm_swell2 = df.iloc[:, 11]  # Second swell mean period (s)
dir_swell2 = df.iloc[:, 12] # Second swell mean direction (degrees)

#tests = {'ona_cut':{'tail':'cutoff','t_color':'blue'},
#        'ona0':{'tail':'steady','t_color':'red'}}

tests = {'ports':{'t_color':'black'},
         'ona0':{'tail':'steady','t_color':'blue'}}

categories = {
    'time': [],
    'fc' : [],
    'hm0': [],
    'tps': [],
    'tm2': [],
}

results = {
    'ona0':{'raw': categories.copy(),
            'ports': categories.copy()}
}

from scipy.io import loadmat

data = loadmat('../../Experiment Port de Palma 20221027 - 20221121/P0_puertos_2hz_v2.mat')
sl=np.transpose(data['SL'])[0]

def matlab_datenum_to_datetime64_array(dn):
    return np.array([
        np.datetime64(
            datetime.fromordinal(int(d))
            + timedelta(days=d % 1)
            - timedelta(days=366)
        )
        for d in np.ravel(dn)
    ]).reshape(np.shape(dn))

ta = matlab_datenum_to_datetime64_array(data['time'].squeeze())

samples_per_hour = 7200

n_hours = len(sl) // samples_per_hour

sl_hourly = np.nanmean(
    sl[:n_hours * samples_per_hour]
    .reshape(n_hours, samples_per_hour),
    axis=1
)

time_hourly = ta[:n_hours * samples_per_hour] \
    .reshape(n_hours, samples_per_hour)[:, 0]

# ==============================================================================
# 4. Main Benchmark & Comparative Analysis
# ==============================================================================
"""Execute Task 1.1 spectral estimation benchmark."""
save_folder=Path.cwd() / "figures"

data_folder = Path.cwd() / ".." / ".." /"Experiment Port de Palma 20221027 - 20221121/Port_Palma_20221121"
general_folder = Path.cwd() / ".." / ".." /"Experiment Port de Palma 20221027 - 20221121"
print("================================================================================")
print("TASK 1.1: Spectral Estimation Baseline (FFT vs. Welch) - CIEM Flume Benchmark")
print("================================================================================")
print(f"Data file: {data_folder.name}")
print(f"Flume depth: h = {wf.TOTAL_DEPTH:.2f} m, Sensor depth: z = -{wf.SENSOR_DEPTH:.2f} m")

t,data = wf.load_ona_allfiles(data_folder)

# Interpolate the low-passed port signal onto the experiment timestamps.
#t0 = time_hourly[0]
#
#time_hourly_num = (time_hourly - t0) / np.timedelta64(1, 's')
#t_num = (t - t0) / np.timedelta64(1, 's')
#
#sl_on_t = np.interp(t_num, time_hourly_num, sl_hourly)
#
#plt.figure()
#plt.plot(t,sl_on_t)

# --------------------------------------------------------------------------
# B. Segment-by-Segment Evaluation (Matching Arduino 1024-sample Burst Size)
# --------------------------------------------------------------------------
#%%
tests = {'ona0':{'file':"Port_Palma_20221121",'t_color':'blue','noise_factor':65}}

summary_stats = {}
excel_rows = []
bad_ts=[]
def excel_number(value):
    value = float(value)
    return value if np.isfinite(value) else None


nplot=970
plt.figure()


for it,test in enumerate(tests.keys()):
    summary_stats[test]={}
    folder=general_folder / tests[test]['file']
    t,data = wf.load_ona_allfiles(folder)
    for dev in results[test].keys():
        hm0 = np.ones(len(t))*np.nan
        tm1 = np.ones(len(t))*np.nan
        tm2 = np.ones(len(t))*np.nan
        tps = np.ones(len(t))*np.nan
        fcs = np.ones(len(t))*np.nan
        for n in range(len(t)):#(len(t)-800,len(t)-700):
            
            if dev=='ports':
                it_ref=np.argmin(abs(ta-np.datetime64(t[n])))
                ona_p=sl[it_ref:it_ref+1024]
                signal=(ona_p-np.mean(ona_p))
                dt=0.5
                corr=False
                wc=False
                qc_flag = wf.series_qc_flag(signal,num_sigma=10)

            else:
                ona_s = data[n]
                signal=(ona_s-np.mean(ona_s))/(wf.GRAVITY*wf.WATER_DENSITY)*100
                dt=0.25
                corr=True
                wc=False
                qc_flag = wf.series_qc_flag(signal,num_sigma=10)
            
            wd=0

            if qc_flag:
                #depth = wf.depth_estimation(ona_s,atm_pressure=1000, units="hPa")
                #depth=8
                #print(f'{test}, dt={dt}')
                p_ona, freq,  df, fcs[n] = spectrum(signal,dt=dt,depth_correction=corr,
                                                    wall_correction=wc, wall_dist=wd,noise_factor=tests[test]['noise_factor'])
                if np.sum(np.isnan(p_ona))==0:
                    hm0[n], tps[n], tm1[n], tm2[n] = wf.calculate_wave_parameters(freq, p_ona, df, f_min=0.05, f_max=0.5)

                if n==nplot:
                
                    plt.semilogy(freq,p_ona,label=f'{test}, Hm0={hm0[n]:.2f}, Tp={tps[n]:.2f}, Tm02={tm2[n]:.2f}')
                    tref=t[n]

                    
                    ppp, fff,  df, fc = spectrum(signal,dt=dt,depth_correction=False,wall_correction=False)
                    plt.semilogy(fff,ppp,label=f'non corrected {test}')
                    plt.semilogy(fff,ppp,label=f'non corrected {test}')
            elif dev=='raw': 
                plt.figure()
                plt.plot(signal)
                bad_signal=signal.copy()
                plt.title(f'QC failed for {dev} at {n}') 
                plt.show()          
        time=t.copy()
        
        results[test][dev]['time']=time
        results[test][dev]['fc']=fcs
    
        for cat in list(categories.keys())[2:]:
            results[test][dev][cat]=eval(cat)
            
            if dev=='ports':
                o = np.array(results[test]['raw'][cat])
                c = np.array(results[test]['ports'][cat])
                valid = np.isfinite(o) & np.isfinite(c)
                o = o[valid]
                c = c[valid]

                if cat=='hm0':
                    plt.figure()
                    plt.plot(o,label='LoCOS-wave',color='b')
                    plt.plot(c,label='PdE radar sensor',color='k')
                    plt.legend()
                
                bias = np.mean(o - c)
                rmse = np.sqrt(np.mean((o - c)**2))
                si = (rmse / np.mean(c)) * 100.0 if np.mean(c) > 0 else np.nan
                r = np.corrcoef(o, c)[0, 1] if len(o) > 2 else np.nan
                rel_err=np.mean(np.abs(o-c)/c)
                summary_stats[test][cat] = {"bias": bias, "rmse": rmse, "si": rel_err*100, "r": r}
                p_upper = cat.upper() if cat != "hm0" else "Hm0"
                excel_rows.append([
                    cat, p_upper, excel_number(np.mean(c)), excel_number(np.mean(o)),
                    excel_number(bias), excel_number(rmse), excel_number(rel_err*100), excel_number(r),
                ])


#plt.title(tref)
#plt.ylim(1e-5,0.3)
plt.legend()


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
        cell.number_format = "0.00"
for column_cells in worksheet.columns:
    column_letter = column_cells[0].column_letter
    worksheet.column_dimensions[column_letter].width = max(
        len(str(cell.value)) for cell in column_cells
    ) + 2
workbook.save(excel_path)
print(f"Saved performance metrics to: {excel_path}")


# %%

# %%

# %%

# %%

#%%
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
#%%
m_size=3

plt.rcParams.update({"font.size": FONT_SIZE})
params_info = [
    ("hm0", "$H_{m0}$ (m)", 0.0, 0.80),
    ("tps", "$T_p$ (s)", 0, 14),
    ("tm2", "$T_{m02}$ (s)", 0, 10),
]


fig, axes = plt.subplots(
    3, 2,
    figsize=(15, 12),
    gridspec_kw={'width_ratios': [2.5, 1]}
)
#x_indices = np.arange(len(results["awac"]["hm0"]))
t_ini=np.where(np.isfinite(results['ona0']['ports']['hm0']))[0][0]

x_indices = results['ona0']['ports']['time'][t_ini:]

t_fi=x_indices[-1]

aux=np.where((time_simar>=x_indices[t_ini]) & (time_simar<=t_fi))[0]


#bursts_per_run = len(starts)
#
#exp_boundaries = [bursts_per_run - 0.5, 2 * bursts_per_run - 0.5]
#exp_labels = [
#    (0.5 * (bursts_per_run - 1), "Experiment 160725_2"),
#    (bursts_per_run + 0.5 * (bursts_per_run - 1), "Experiment 160725_3"),
#    (2 * bursts_per_run + 0.5 * (bursts_per_run - 1), "Experiment 160725_4"),
#]

# Subplot 1: Hm0
ax = axes[0,0]
ax.plot(x_indices, results['ona0']["ports"]["hm0"][t_ini:],  color="k",ls='',marker='o', lw=1.4, ms=m_size, label="PdE's radar sensor")
ax.plot(x_indices, results['ona0']['raw']["hm0"][t_ini:], color='b',marker="o", ls='', ms=m_size, label="LoCOS-wave")
#ax.plot(time_simar[aux], hs[aux], color='g', marker="o", ls='', ms=m_size, label="Simar wave gauge")
#ax.plot(results['ona2']['raw']["time"], results['ona2']['raw']["hm0"], color='r',marker="o", ls='', ms=m_size, label="LoCOS-wave 2")

ax.set_ylabel("$H_{m0}$ (m)")
#ax.set_title("Wave Parameter Evolution across Sliding Burst Windows (1024 samples / 256 s each)", fontsize=12, pad=22)
(_, _, lim_min, lim_max)=params_info[0]
ax.set_ylim(lim_min, lim_max)
ax.grid(True, linestyle="--", alpha=0.6)
#ax.legend(loc="lower right", framealpha=0.9)
fig.legend(
    loc='upper left',
    bbox_to_anchor=(0.05, 0.68),
    ncol=4
)
ax.text(
    0.02, 1.1,
    f"1st Experiment from {x_indices[0].strftime('%Y-%m-%d')} to {x_indices[-1].strftime('%Y-%m-%d')}",
    transform=ax.transAxes,
    ha='left',
    va='bottom',fontsize=FONT_SIZE+3,
    fontweight='bold'
)

# Subplot 2: Tp
ax = axes[1,0]
ax.plot(x_indices, results['ona0']["ports"]["tps"][t_ini:],  color="k",ls='',marker='o', lw=1.4, ms=m_size, label="PdE radar sensor")
ax.plot(x_indices, results['ona0']['raw']["tps"][t_ini:], color='b',marker="o", ls='', ms=m_size, label="LoCOS-wave")
#ax.plot(time_simar[aux], tp[aux], color='g', marker="o", ls='', ms=m_size, label="Simar wave gauge")
#ax.plot(results['ona2']['raw']["time"], results['ona2']['raw']["tps"], color='r',marker="o", ls='', ms=m_size, label="LoCOS-wave 2")
#ax.plot(x_indices, results["fft_raw"]["tp_ona"], "r:^", lw=1.2, ms=4, label="LoCOS-wave Direct FFT ($N=1024$)")
ax.set_ylabel("$T_p$ (s)")
(_, _, lim_min, lim_max)=params_info[1]
ax.set_ylim(lim_min, lim_max)
ax.grid(True, linestyle="--", alpha=0.6)
#ax.legend(loc="upper right", framealpha=0.9)

# Subplot 3: Tm02
ax = axes[2,0]
ax.plot(x_indices, results['ona0']["ports"]["tm2"][t_ini:],  color="k",ls='',marker='o', lw=1.4, ms=m_size, label="PdE radar sensor")
ax.plot(x_indices, results['ona0']['raw']["tm2"][t_ini:], color='b',marker="o", ls='', ms=m_size, label="LoCOS-wave")

#ax.plot(results['ona2']['raw']["time"], results['ona2']['raw']["tm2"], color='r',marker="o", ls='', ms=m_size, label="LoCOS-wave 2")
#ax.set_xlabel("Burst Window Index (256 s each, 50% overlap)", fontsize=11)
ax.set_ylabel("$T_{m02}$ (s)")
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
    ("ports", "Direct FFT (N=1024, Boxcar)", "red"),
    ("interp", "Welch (L=256, 50% overlap)", "blue"),
]

for ax in axes[:, 0]:
    #ax.tick_params(axis="x", labelrotation=20)
    #plt.setp(ax.get_xticklabels(), ha="right")
    # Tick labels: day-month only
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d-%b'))

    # Optional: control tick spacing
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))

    # Year in bottom-right corner
    year = time[-1].year
    ax.text(
        1.0, -0.12, str(year),
        transform=ax.transAxes,
        ha='right',
        va='top'
    )

#fig, axes = plt.subplots(3, 2, figsize=(8, 16))

for col_idx,test in enumerate([list(tests.keys())[0]]):
    for row_idx, (p_id, p_label, lim_min, lim_max) in enumerate(params_info):
        ax = axes[row_idx, col_idx+1]
        c_vals = np.array(results[test]['ports'][f"{p_id}"])
        o_vals = np.array(results[test]['raw'][f"{p_id}"])
        st = summary_stats[test][p_id]

        valid_mask = np.isfinite(c_vals) & np.isfinite(o_vals)
        c_clean = c_vals[valid_mask]
        o_clean = o_vals[valid_mask]

        ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", lw=1.2, label="1:1 Perfect Agreement")
        #ax.scatter(c_clean, o_clean, color=tests[test]['t_color'], edgecolors="black", s=50, alpha=0.75, zorder=3,
        #            label=f"LoCOS-wave")
        wf.density_scatter(c_clean, o_clean, ax=ax, s=5, cmap='jet', sort=True)
                        

        

        # Analytical Linear Regression
        if len(c_clean) > 2 and np.var(c_clean) > 1e-12:
            slope = np.cov(c_clean, o_clean)[0, 1] / np.var(c_clean)
            intercept = np.mean(o_clean) - slope * np.mean(c_clean)
            x_fit = np.linspace(lim_min, lim_max, 50)
            ax.plot(x_fit, slope * x_fit + intercept, "r-", lw=1.4,
                    label=f"Fit: y = {slope:.2f}x + {intercept:.2f}")

        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)
        ax.set_xlabel(f"PdE's radar {p_label}")
        ax.set_ylabel(f"LoCOS-wave {p_label}")
        if row_idx==555:
            ax.set_title(f"[{m_title}]\n{p_label}: RMSE={st['rmse']:.2f},\nBias={st['bias']:+.2f}, RE={st['si']:.2f}%, r={st['r']:.2f}")
        else:
            ax.set_title(f"{p_label}: RMSE={st['rmse']:.2f},\nBias={st['bias']:+.2f}, RE={st['si']:.2f}%, r={st['r']:.2f}")
        ax.grid(True, linestyle="--", alpha=0.6)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            [handles[1]],
            [labels[1]],
            loc="upper left",fontsize=FONT_SIZE-2,
        )


plt.tight_layout()
fig3_path = save_folder / "Fig5_density_comparison_ports_2022_v3.png"
safe_savefig(fig, fig3_path, dpi=300)
plt.close(fig)
print(f"Saved: {fig3_path.name}")

print("\nTask 1.1 execution completed successfully.")
print("================================================================================")


# %%

# %%

# %%

# %%

# %%
