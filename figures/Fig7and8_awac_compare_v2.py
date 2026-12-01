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
import pandas as pd
import matplotlib.dates as mdates
import xarray as xr
from importlib import reload
from openpyxl import Workbook
from openpyxl.worksheet.table import Table, TableStyleInfo



import sys
sys.path.insert(0, r"../")

import wave_functions as wf
reload(wf)
DEPTH=8

FONT_SIZE = 14
plt.rcParams.update({"font.size": FONT_SIZE})
EXCEL_OUTPUT_FILE = "Table3a_adcp_acoustic_comparison.xlsx"

def spectrum(signal,dt=0.25,tail='steady',depth_correction=True,noise_factor=65):
    return wf.calculate_wave_spectrum(
        signal, dt, DEPTH, DEPTH, resolution=1,
        Tmin=1, Tmax=20.0,  
        tail_method=tail, nfft=512, overlap=0.5, hmin=0.1,
        depth_correction=depth_correction,
        noise_factor=noise_factor)



tests = {'ona_std':{'tail':'steady','t_color':'blue'}}

categories = {
    'time': [],
    'fc' : [],
    'hm0': [],
    'tm2': [],
    'tps': [],
    'inrange':[],
}

results = {
    'apres': {
        'raw': categories.copy(),
        'interp': categories.copy(),
    },
    'adist': {
            'raw': categories.copy(),
            'interp': categories.copy(),
        },
    'ona_cut': categories.copy(),
    'ona_std': categories.copy()
}

# ==============================================================================
# 4. Main Benchmark & Comparative Analysis
# ==============================================================================
folder = Path("../../Experiment La Marquesa 202502/")
file = "adcp_data.nc"

filename = folder / file
adcp = xr.load_dataset(filename)

ta=adcp['time'].values
results['apres']['raw']={'time':ta,'fc':[],
                        'hm0':adcp['Hm0_pb'].values,
                        'tm1':[],
                        'tm2':adcp['Tm2_pb'].values,
                        'tps':adcp['Tps_pb'].values}

results['adist']['raw']={'time':ta,'fc':[],
                        'hm0':adcp['Hm0_sl'].values,
                        'tm1':[],
                        'tm2':adcp['Tm2_sl'].values,
                        'tps':adcp['Tps_sl'].values}

# ==============================================================================
# 4. Main Benchmark & Comparative Analysis
# ==============================================================================
"""Execute Task 1.1 spectral estimation benchmark."""
save_folder=Path.cwd() / "figures" 

data_folder = Path.cwd() / ".." / ".."/"Experiment La Marquesa 202502"/ "onadetes"
t,data = wf.load_ona_allfiles(data_folder)
t=pd.to_datetime(t)


mask = (t >= '2025-02-18 08:00:00') & (t < '2025-03-28 08:00:00')

t = t[mask]
t=np.array(t)
data = np.asarray(data)[mask]

results['apres']['interp']['time']=t
results['adist']['interp']['time']=t

t_num = t.astype('int64') / 1e9
ta_num = ta.astype('int64') / 1e9

for cat in list(categories.keys())[2:-1]:
    c = np.array(results[f"apres"]['raw'][cat])
    results['apres']['interp'][cat]= np.interp(t_num,ta_num, c)
    c = np.array(results[f"adist"]['raw'][cat])
    results['adist']['interp'][cat]= np.interp(t_num,ta_num, c)


# --------------------------------------------------------------------------
# B. Segment-by-Segment Evaluation (Matching Arduino 1024-sample Burst Size)
# --------------------------------------------------------------------------
summary_stats = {}
summary_stats_pres = {}
excel_rows = []
excel_rows_pres = []
def excel_number(value):
    value = float(value)
    return value if np.isfinite(value) else None
nplot=90
plt.figure()
for it,test in enumerate(tests.keys()):
    summary_stats[test]={}
    summary_stats_pres[test]={}
    
    hm0 = np.ones(len(t))*np.nan
    tm1 = np.ones(len(t))*np.nan
    tm2 = np.ones(len(t))*np.nan
    tps = np.ones(len(t))*np.nan
    fcs = np.ones(len(t))*np.nan
    for n in range(len(t)):
        ona_s = data[n]
        signal=(ona_s-np.mean(ona_s))/(wf.GRAVITY*wf.WATER_DENSITY)*100
        qc_flag = wf.series_qc_flag(signal,num_sigma=4)
        if np.mean(ona_s)>=1200 & qc_flag:
            depth = wf.depth_estimation(ona_s,atm_pressure=1000, units="hPa")
            depth=8
            p_ona, freq,  df, fcs[n] = spectrum(signal,tail=tests[test]['tail'])
            hm0[n], tps[n], tm1[n], tm2[n] = wf.calculate_wave_parameters(freq, p_ona, df, f_min=0.05, f_max=1)

            if n==nplot:
                plt.semilogy(freq,p_ona,label=test)
                tref=t[n]
                id_apres=np.argmin(abs(results['apres']['raw']['time']-tref))
                print(results['apres']['raw']['time'][id_apres])
                ff,pp=wf.jonswap_from_parameters(results['apres']['raw']['hm0'][id_apres], results['apres']['raw']['tps'][id_apres], results['apres']['raw']['tm2'][id_apres],fmin=freq[0], fmax=freq[-1], df=df)
                plt.semilogy(ff,pp,label='ADCP recontructuction')
                #ff,pp=wf.jonswap(results['apres']['raw']['hm0'][id_apres], results['apres']['raw']['tps'][id_apres])
                #ff,pp=wf.jonswap(hm0[n],tps[n],fmin=freq[0], fmax=freq[-1], df=df)
                #plt.semilogy(ff,pp,label='apres no tm2')

                

                ppp, fff,  df, fc = spectrum(signal,tail='steady',depth_correction=False)
                plt.semilogy(fff,ppp,label='non corrected')
                correct=p_ona/ppp

                
                plt.semilogy(ff,pp/correct,label='apres no tm2')

                
                plt.vlines(fcs[n],0,0.2)
                #plt.vlines(fcs[n]*0.9,0,0.2)

                print('apres',results['apres']['raw']['hm0'][id_apres], results['apres']['raw']['tps'][id_apres])
                print('Ona',hm0[n],tps[n],f'Tcut: {1/fcs[n]}',f'Ttreball: {1/(fcs[n])*1.1}')
        else: 
            plt.figure()
            plt.plot(signal)
            bad_signal=signal.copy()
            plt.title(f'QC failed for at {n}') 
            plt.show() 
    # filter by time

    time=t.copy()

    print(len(time))

    aux=np.where(~np.isnan(hm0))[0]
    
    time=time[aux]
    fcs=fcs[aux]
    hm0=hm0[aux]
    tm1=tm1[aux]
    tm2=tm2[aux]
    tps=tps[aux]
    
    results[test]['time']=time
    results[test]['fc']=fcs
    inrange=np.where(1/tps<=fcs/1.5)[0]
    results[test]['inrange']=inrange
    #if it==0:
        #results[f"adist"]['interp']['time']=time
    for param, unit in [("hm0", "m"), ("tps", "s"), ("tm2", "s")]:
        results[test][param]=eval(param)
        o = eval(param)
        if it==0:
            a=np.array(results[f"apres"]['interp'][param][aux])
            results[f"apres"]['interp'][param]=a.copy()
        c = np.array(results[f"apres"]['interp'][param])
        d = np.array(results[f"adist"]['interp'][param])
        o=o[inrange]
        c=c[inrange]
        d=d[inrange]
        valid = np.isfinite(o) & np.isfinite(c)
        o = o[valid]
        c = c[valid]
        d = d[valid]
        print(param)

        plt.figure()
        plt.plot(o,label="LoCOS-Wave")
        plt.plot(c,label="ADCP-pres")
        plt.plot(d,label="ADCP-sl")
    


        plt.title(f"{param} comparison")
        plt.legend()
        plt.show()
        
        
        bias = np.mean(o - c)
        rmse = np.sqrt(np.mean((o - c)**2))
        si = (rmse / np.mean(c)) * 100.0 if np.mean(c) > 0 else np.nan
        rel_err=np.mean(np.abs(o-c)/c)
        r = np.corrcoef(o, c)[0, 1] if len(o) > 2 else np.nan
    
        summary_stats_pres[test][param] = {"bias": bias, "rmse": rmse, "si": rel_err*100, "r": r}
        p_upper = param.upper() if param != "hm0" else "Hm0"
        excel_rows_pres.append([
            param, p_upper, excel_number(np.mean(c)), excel_number(np.mean(o)),
            excel_number(bias), excel_number(rmse), excel_number(rel_err*100), excel_number(r),
        ])
        bias = np.mean(o - d)
        rmse = np.sqrt(np.mean((o - d)**2))
        si = (rmse / np.mean(d)) * 100.0 if np.mean(d) > 0 else np.nan
        rel_err=np.mean(np.abs(o-d)/d)
        r = np.corrcoef(o, d)[0, 1] if len(o) > 2 else np.nan
        summary_stats[test][param] = {"bias": bias, "rmse": rmse, "si": rel_err*100, "r": r}
                
        
        p_upper = param.upper() if param != "hm0" else "Hm0"
        excel_rows.append([
            param, p_upper, excel_number(np.mean(c)), excel_number(np.mean(o)),
            excel_number(bias), excel_number(rmse), excel_number(rel_err*100), excel_number(r),
        ])

#plt.title(tref)
plt.ylim(1e-6,0.3)
plt.legend()



excel_path = save_folder / EXCEL_OUTPUT_FILE
excel_path.parent.mkdir(parents=True, exist_ok=True)
workbook = Workbook()
worksheet = workbook.active
worksheet.title = "Performance Metrics"
worksheet.append([
    "Spectral Method", "Param", "Acoustic Mean", "LoCOS-Wave Mean",
    "Bias", "RMSE", "SI (%)", "r",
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

EXCEL_OUTPUT_FILE = "Table3b_adcp_pressure_comparison.xlsx"
excel_path = save_folder / EXCEL_OUTPUT_FILE
excel_path.parent.mkdir(parents=True, exist_ok=True)
workbook = Workbook()
worksheet = workbook.active
worksheet.title = "Performance Metrics"
worksheet.append([
    "Spectral Method", "Param", "Acoustic Mean", "LoCOS-Wave Mean",
    "Bias", "RMSE", "SI (%)", "r",
])
for row in excel_rows_pres:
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
params_info = [
    ("hm0", "$H_{m0}$ (m)", 0.4, 0.62),
    ("tp", "$T_p$ (s)", 2.8, 4.2),
    ("tm02", "$T_{m02}$ (s)", 2.5, 3),
]

params_info = [
    ("hm0", "$H_{m0}$ (m)", 0, 1),
    ("tps", "$T_p$ (s)", 0, 10),
    ("tm2", "$T_{m02}$ (s)", 0, 8),
]

m_size=5

fig, axes = plt.subplots(
    3, 1,
    figsize=(15, 12)
)

x_indices = results['apres']['interp']['time']
# Subplot 1: Hm0
ax = axes[0]
ax.plot(x_indices, results["apres"]["interp"]["hm0"],  "r-o", lw=2.0, ms=m_size, label="ADCP-Pressure")
ax.plot(x_indices, results["adist"]["interp"]["hm0"],  "k-o", lw=2.0, ms=m_size, label="ADCP")

ax.plot(x_indices, results['ona_std']["hm0"], color='b',marker="o", ls='', ms=m_size, label="LoCOS-wave")
ax.set_ylabel("$H_{m0}$ (m)")
(_, _, lim_min, lim_max)=params_info[0]
ax.set_ylim(lim_min, lim_max)
ax.grid(True, linestyle="--", alpha=0.6)
#ax.legend(loc="lower right", framealpha=0.9)
axes[0].legend(loc="upper right",ncols=3)
ax.text(0.01, 0.97, 'a)', 
        transform=ax.transAxes,
        fontsize=16,
        fontweight='bold',
        va='top',
        ha='left')

# Subplot 2: Tp
ax = axes[1]
ax.plot(x_indices, results["apres"]["interp"]["tps"],  "r-o", lw=2.0, ms=m_size+4, label="ADCP-pres")
ax.plot(x_indices, results["adist"]["interp"]["tps"],  "k-o", lw=2.0, ms=m_size, label="ADCP-dist")

ax.plot(x_indices, results['ona_std']["tps"], color='b',marker="o", ls='', ms=m_size, label="LoCOS-wave Welch ($L=256$, $\\nu \\approx 13.4$)")
ax.set_ylabel("$T_p$ (s)")
(_, _, lim_min, lim_max)=params_info[1]
ax.set_ylim(lim_min, lim_max)
ax.grid(True, linestyle="--", alpha=0.6)
ax.text(0.01, 0.97, 'b)', 
        transform=ax.transAxes,
        fontsize=16,
        fontweight='bold',
        va='top',
        ha='left')

# Subplot 3: Tm02
ax = axes[2]
ax.plot(x_indices, results["apres"]["interp"]["tm2"],  "r-o", lw=2.0, ms=m_size, label="ADCP-pres")
ax.plot(x_indices, results["adist"]["interp"]["tm2"],  "k-o", lw=2.0, ms=m_size, label="ADCP-dist")
ax.plot(x_indices, results['ona_std']["tm2"], color='blue',marker="o", ls='', ms=m_size, label="LoCOS-wave Welch ($L=256$, $\\nu \\approx 13.4$)")
#ax.set_xlabel("Burst Window Index (256 s each, 50% overlap)", fontsize=11)
ax.set_ylabel("$T_{m02}$ (s)")
(_, _, lim_min, lim_max)=params_info[2]
ax.set_ylim(lim_min, lim_max)
ax.grid(True, linestyle="--", alpha=0.6)

ax.text(0.01, 0.97, 'c)', 
        transform=ax.transAxes,
        fontsize=16,
        fontweight='bold',
        va='top',
        ha='left')

for ax in axes:
    #ax.tick_params(axis="x", labelrotation=20)
    #plt.setp(ax.get_xticklabels(), ha="right")
    # Tick labels: day-month only
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d-%b'))

    # Optional: control tick spacing
    #ax.xaxis.set_major_locator(mdates.MonthLocator())

    # Year in bottom-right corner
    year = time[-1].astype('datetime64[Y]').astype(int) + 1970
    ax.text(
        1.0, -0.12, str(year),
        transform=ax.transAxes,
        ha='right',
        va='top'
    )

plt.show()

# Figure 3: Comprehensive Multi-Method Scatter Plots (3x3 Grid: FFT, Welch L=512, Welch L=256)
methods_to_plot = [
    ("apres", "Direct FFT (N=1024, Boxcar)", "red"),
    ("interp", "Welch (L=256, 50% overlap)", "blue"),
]
fig.tight_layout()
fig3_path = save_folder / "Fig7_ts_comparison_adcp_re.png"
safe_savefig(fig, fig3_path, dpi=300)
plt.close(fig)
print(f"Saved: {fig3_path.name}")

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)
#fig, axes = plt.subplots(3, 2, figsize=(8, 16))
for row_idx,test in enumerate(tests):
    for col_idx, (p_id, p_label, lim_min, lim_max) in enumerate(params_info):
        ax = axes[row_idx, col_idx]
        c_vals = np.array(results['apres']['interp'][f"{p_id}"])
        o_vals = np.array(results[test][f"{p_id}"])
        #c_raw = np.array(results['apres']['interp'][f"{p_id}"])
        #o_raw = np.array(results[test][f"{p_id}"])
        st = summary_stats_pres[test][p_id]

        valid_mask = np.isfinite(c_vals) & np.isfinite(o_vals)
        c_clean = c_vals[valid_mask]
        o_clean = o_vals[valid_mask]

        ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", lw=1.2, label="1:1 Perfect Agreement")
        #ax.scatter(c_raw, o_raw, color='gray', edgecolors="black", s=50, alpha=0.75, zorder=3,
         #                           label=f"Onadetes")
        #ax.scatter(c_clean, o_clean, color=tests[test]['t_color'], edgecolors="black", s=50, alpha=0.75, zorder=3,
        #            label=f"Onadetes")
        wf.density_scatter(c_clean, o_clean, ax=ax, s=5, cmap='jet',sort=True)

        

        # Analytical Linear Regression
        if len(c_clean) > 2 and np.var(c_clean) > 1e-12:
            slope = np.cov(c_clean, o_clean)[0, 1] / np.var(c_clean)
            intercept = np.mean(o_clean) - slope * np.mean(c_clean)
            x_fit = np.linspace(lim_min, lim_max, 50)
            ax.plot(x_fit, slope * x_fit + intercept, "r-", lw=1.4,
                    label=f"Fit: y = {slope:.2f}x + {intercept:.2f}")

        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)
        ax.set_xlabel(f"ADCP-Pressure {p_label}")
        ax.set_ylabel(f"LoCOS-wave {p_label}")
        if row_idx==555:
            ax.set_title(f"[{m_title}]\n{p_label}: RMSE={st['rmse']:.2f},\nBias={st['bias']:+.2f}, RE={st['si']:.1f}%, r={st['r']:.2f}")
        else:
            ax.set_title(f"{p_label}: RMSE={st['rmse']:.2f},\nBias={st['bias']:+.2f}, RE={st['si']:.1f}%, r={st['r']:.2f}")
        ax.grid(True, linestyle="--", alpha=0.6)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            [handles[1]],
            [labels[1]],
            loc="upper left", fontsize=FONT_SIZE*0.8
        )

for row_idx,test in enumerate(tests):
    for col_idx, (p_id, p_label, lim_min, lim_max) in enumerate(params_info):
        ax = axes[row_idx+1, col_idx]
        c_vals = np.array(results['adist']['interp'][f"{p_id}"])
        o_vals = np.array(results[test][f"{p_id}"])
        #c_raw = np.array(results['apres']['interp'][f"{p_id}"])
        #o_raw = np.array(results[test][f"{p_id}"])
        st = summary_stats[test][p_id]

        valid_mask = np.isfinite(c_vals) & np.isfinite(o_vals)
        c_clean = c_vals[valid_mask]
        o_clean = o_vals[valid_mask]

        ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", lw=1.2, label="1:1 Perfect Agreement")
        #ax.scatter(c_raw, o_raw, color='gray', edgecolors="black", s=50, alpha=0.75, zorder=3,
         #                           label=f"Onadetes")
        #ax.scatter(c_clean, o_clean, color=tests[test]['t_color'], edgecolors="black", s=50, alpha=0.75, zorder=3,
        #            label=f"Onadetes")
        wf.density_scatter(c_clean, o_clean, ax=ax, s=5, cmap='jet',sort=True)

        

        # Analytical Linear Regression
        if len(c_clean) > 2 and np.var(c_clean) > 1e-12:
            slope = np.cov(c_clean, o_clean)[0, 1] / np.var(c_clean)
            intercept = np.mean(o_clean) - slope * np.mean(c_clean)
            x_fit = np.linspace(lim_min, lim_max, 50)
            ax.plot(x_fit, slope * x_fit + intercept, "r-", lw=1.4,
                    label=f"Fit: y = {slope:.2f}x + {intercept:.2f}")

        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)
        ax.set_xlabel(f"ADCP {p_label}")
        ax.set_ylabel(f"LoCOS-wave {p_label}")
        if row_idx==555:
            ax.set_title(f"[{m_title}]\n{p_label}: RMSE={st['rmse']:.2f},\nBias={st['bias']:+.2f}, RE={st['si']:.1f}%, r={st['r']:.2f}")
        else:
            ax.set_title(f"{p_label}: RMSE={st['rmse']:.2f},\nBias={st['bias']:+.2f}, RE={st['si']:.1f}%, r={st['r']:.2f}")
        ax.grid(True, linestyle="--", alpha=0.6)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            [handles[1]],
            [labels[1]],
            loc="upper left", fontsize=FONT_SIZE*0.8
        )



#fig.suptitle('My figure title', fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.965], h_pad=2.5)
fig.text(0.05, 0.49, 'Comparison between LoCOS and ADCP wave bulk parameters',
         ha='left', va='top',
         fontsize=16, fontweight='bold')
fig.text(0.05, 0.98, 'Comparison between LoCOS and ADCP-Pressure wave bulk parameters',
         ha='left', va='top',
         fontsize=16, fontweight='bold')
#fig.subplots_adjust(top=0.88)
#fig.subplots_adjust(hspace=0.4)
plt.show()

#
fig3_path = save_folder / "Fig8_scatter_comparison_adcp_re.png"
safe_savefig(fig, fig3_path, dpi=300)
plt.close(fig)
print(f"Saved: {fig3_path.name}")

print("\nTask 1.1 execution completed successfully.")
print("================================================================================")



# %%

# %%

# %%
