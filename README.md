# LoCOS wave functions

`wave_functions.py` provides pressure-to-depth conversion, linear-wave
dispersion and pressure response, spectral synthesis/estimation, data loading,
quality checks, filtering, and density-colored plots. This page describes the
current implementation; see [INCIDENCES.md](INCIDENCES.md) before relying on
the flagged edge cases.

## Function reference

| Function | Purpose |
|---|---|
| `depth_estimation` | Estimate depth from measured and atmospheric pressure. |
| `solve_dispersion_wavenumber` | Solve the linear dispersion relation for wavenumber. |
| `pressure_response_factor` | Compute the linear pressure attenuation factor at a sensor. |
| `jonswap` | Build a JONSWAP spectrum scaled to a target significant wave height. |
| `jonswap_from_parameters` | Fit JONSWAP peak enhancement to Hm0, Tp, and Tm02. |
| `welch_degrees_of_freedom` | Return Welch equivalent degrees of freedom and segment count. |
| `compute_fft_psd` | Estimate a one-sided periodogram using one FFT window. |
| `compute_welch_psd` | Estimate a one-sided PSD using averaged Welch segments. |
| `calculate_wave_parameters` | Calculate Hm0, Tp, Tm01, and Tm02 in a frequency band. |
| `_regularized_gamma_p` | Evaluate the regularized lower incomplete gamma function. |
| `_chi_square_quantile` | Compute a chi-square quantile using the local gamma implementation. |
| `_welch_degrees_of_freedom` | Compute Welch equivalent degrees of freedom (internal variant). |
| `calculate_wave_spectrum` | Estimate and optionally correct a pressure spectrum. |
| `load_ciem_data` | Read CIEM text data and downsample from its assumed 40 Hz rate. |
| `load_ona_allfiles` | Read ONA timestamps and associated DAT-file sample arrays. |
| `density_scatter` | Plot finite coordinate pairs colored by kernel density estimate. |
| `percentage_density_scatter` | Plot finite pairs colored by 2D-bin share of observations. |
| `series_qc_flag` | Return whether all values pass a standard-deviation outlier check. |
| `high_pass_filter` | Apply a zero-phase Butterworth high-pass filter. |

Private helpers are prefixed with `_`; the public-facing functions are the
remaining names. Units and edge cases are documented in the function
docstrings. The module also exposes flume constants `GRAVITY`,
`WATER_DENSITY`, `TOTAL_DEPTH`, `SENSOR_ELEVATION`, and `SENSOR_DEPTH`.
