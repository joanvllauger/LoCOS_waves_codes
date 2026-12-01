"""
Authors: Onadetes / LoCOS-Wave Project
Date: 2026-09-23
"""
import math
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.signal import butter, sosfiltfilt

# ==============================================================================
# 1. Physical Constants & Dispersion Relation Solver
# ==============================================================================
GRAVITY = 9.81           # Gravitational acceleration [m/s^2]
WATER_DENSITY = 1025.0   # Seawater density [kg/m^3]
TOTAL_DEPTH = 2.767      # Total flume water depth [m]
SENSOR_ELEVATION = 0.18  # Sensor elevation above the flume bottom [m]
# Sensor depth below the undisturbed free surface:
SENSOR_DEPTH = TOTAL_DEPTH - SENSOR_ELEVATION  # 2.749 m


def depth_estimation(pressure, atm_pressure=1024, density=WATER_DENSITY,
                     gravity=GRAVITY, units="hPa"):
    """Estimate water depth from pressure and atmospheric pressure.

    Parameters
    ----------
    pressure : float or array-like
        Measured pressure. ``units="hPa"`` (the default) converts it by 100;
        ``units="dBar"`` converts it by 10000; other values leave it unchanged.
    atm_pressure : float or array-like
        Atmospheric pressure in hPa, always converted by 100 in the calculation.
    density : float, optional
        Water density in kg/m^3. Defaults to 1025.0 (seawater).
    gravity : float, optional
        Gravitational acceleration in m/s^2. Defaults to 9.8.

    Returns
    -------
    float
        Estimated mean water depth in metres, regardless of input array shape.
    """
    pressure = np.asarray(pressure, dtype=float)

    if not np.all(np.isfinite(pressure)) or not np.all(np.isfinite(atm_pressure)):
        raise ValueError("pressure and atm_pressure must contain only finite values")
    if not np.isfinite(density) or density <= 0:
        raise ValueError("density must be a finite, strictly positive value")
    if not np.isfinite(gravity) or gravity <= 0:
        raise ValueError("gravity must be a finite, strictly positive value")

    if units=="hPa":
        pressure=pressure*100
    elif units=="dBar":
        pressure=pressure*10000

    depth = (np.mean(pressure) - atm_pressure*100) / (density * gravity)
    return depth

def solve_dispersion_wavenumber(frequency, depth, g=GRAVITY, tol=1e-12, max_iter=25):
    """Solve the linear wave dispersion relation omega^2 = g * k * tanh(k * depth).

    Uses the highly accurate Guo (2002) explicit approximation as the initial
    guess, followed by Newton-Raphson refinement to double precision.

    Parameters
    ----------
    frequency : float or array-like
        Wave frequency in Hz.
    depth : float
        Water depth in metres.
    g : float, optional
        Gravitational acceleration in m/s^2.
    tol : float, optional
        Convergence tolerance for |delta_k|.
    max_iter : int, optional
        Maximum Newton-Raphson iterations.

    Returns
    -------
    k : float or numpy.ndarray
        Wavenumber in rad/m.
    """
    freq = np.asarray(frequency, dtype=float)
    scalar_input = (freq.ndim == 0)
    f = np.atleast_1d(np.abs(freq))
    k = np.zeros_like(f)

    pos = f > 1e-6
    if not np.any(pos):
        return k.item() if scalar_input else k

    omega = 2.0 * np.pi * f[pos]
    y = omega**2 * depth / g

    # Guo (2002) explicit approximation
    kh = y / (1.0 - np.exp(-(y**0.625)))**0.4

    for _ in range(max_iter):
        th = np.tanh(kh)
        f_val = kh * th - y
        df_val = th + kh * (1.0 - th**2)
        d_kh = f_val / df_val
        kh -= d_kh
        if np.all(np.abs(d_kh) < tol):
            break

    k[pos] = kh / depth
    return k.item() if scalar_input else k


def pressure_response_factor(k, depth, z_sensor):
    """Return the linear hydrodynamic pressure attenuation factor K_p(f).

    Kp = cosh(k * (depth + z)) / cosh(k * depth)
    where z is the sensor vertical coordinate (z = 0 at surface, z = -depth at bottom).

    Parameters
    ----------
    k : float or array-like
        Wavenumber in rad/m.
    depth : float
        Total water depth in metres.
    z_sensor : float
        Sensor elevation relative to surface (negative, e.g. -2.749 m).

    Returns
    -------
    Kp : float or array-like
        Dimensionless pressure attenuation factor in (0, 1].
    """
    k = np.asarray(k, dtype=float)
    # Distance from bottom to sensor = depth + z_sensor
    dist_bottom = depth + z_sensor
    return np.cosh(k * dist_bottom) / np.cosh(k * depth)

from scipy.optimize import brentq
from scipy.integrate import trapezoid


def jonswap(Hm0, Tp, gamma=3.3,
            fmin=0.02, fmax=1.0, df=0.001):
    """Return frequency and density arrays for a Hm0-scaled JONSWAP spectrum.

    Hm0 is in metres, Tp in seconds, and fmin/fmax/df define the frequency
    grid in Hz. Gamma controls peak enhancement.
    """

    fp = 1 / Tp
    f = np.arange(fmin, fmax + df, df)

    sigma = np.where(f <= fp, 0.07, 0.09)

    # JONSWAP spectral shape
    S = (
        f**-5
        * np.exp(-1.25 * (fp / f)**4)
        * gamma**(
            np.exp(-(f - fp)**2 /
                   (2 * sigma**2 * fp**2))
        )
    )

    # Scale spectrum to desired Hm0
    m0 = trapezoid(S, f)

    S *= (Hm0 / (4 * np.sqrt(m0)))**2

    return f, S

def jonswap_from_parameters(Hm0, Tp, Tm02, fmin=0.02, fmax=1.0, df=0.001,
                            strict=False):
    """Fit JONSWAP peak enhancement to Hm0, Tp, and Tm02.

    Returns frequency [Hz] and spectral density arrays. If Tm02 is not
    attainable, warns and uses the closest bound, or raises when strict=True.
    """

    g = 9.81

    if not np.all(np.isfinite([Hm0, Tp, Tm02])) or Hm0 <= 0 or Tp <= 0 or Tm02 <= 0:
        raise ValueError("Hm0, Tp, and Tm02 must be finite and strictly positive")

    fp = 1.0 / Tp
    f = np.arange(fmin, fmax + df, df)

    sigma = np.where(f <= fp, 0.07, 0.09)

    # Base Pierson-Moskowitz spectrum
    base = (
        g**2 / (2*np.pi)**4
        * f**(-5)
        * np.exp(-1.25 * (fp / f)**4)
    )

    def spectrum(gamma):
        """Build the Hm0-scaled spectrum for one peak-enhancement value."""

        peak_enhancement = gamma ** np.exp(
            -(f - fp)**2 / (2 * sigma**2 * fp**2)
        )

        S = base * peak_enhancement

        # Scale to the desired Hm0
        m0 = trapezoid(S, f)
        S *= (Hm0 / (4 * np.sqrt(m0)))**2

        return S

    def error(gamma):
        """Return modeled-minus-requested Tm02 for a peak-enhancement value."""

        S = spectrum(gamma)

        m0 = trapezoid(S, f)
        m2 = trapezoid(f**2 * S, f)

        Tm02_model = np.sqrt(m0 / m2)

        return Tm02_model - Tm02

    # Find gamma, expanding the upper bound when the measured period requires
    # a sharper peak than gamma=20 can provide.
    gamma_min = 1.0
    gamma_max = 20.0
    error_min = error(gamma_min)
    error_max = error(gamma_max)
    while error_min * error_max > 0 and error_max < 0 and gamma_max < 1e6:
        gamma_max *= 2.0
        error_max = error(gamma_max)

    if error_min * error_max > 0:
        tm02_min = Tm02 + error_min
        tm02_max = Tm02 + error_max
        message = (
            f"Tm02={Tm02:g} s is outside the JONSWAP range "
            f"[{min(tm02_min, tm02_max):g}, {max(tm02_min, tm02_max):g}] s "
            f"for Tp={Tp:g} s and f=[{fmin:g}, {fmax:g}] Hz"
        )
        if strict:
            raise ValueError(message)
        warnings.warn(message + "; using the closest spectrum", UserWarning,
                       stacklevel=2)
        gamma = gamma_min if error_min > 0 else gamma_max
    else:
        gamma = brentq(error, gamma_min, gamma_max)

    psd = spectrum(gamma)

    return f, psd

# ==============================================================================
# 2. Spectral Estimation Functions
# ==============================================================================
def welch_degrees_of_freedom(n_total, segment_length, overlap=0.5):
    """Return Welch equivalent degrees of freedom and segment count.

    Uses the supplied sample count, segment length, and fractional overlap
    with a Hann window.
    """
    step = int(round(segment_length * (1.0 - overlap)))
    m_segments = 1 + (n_total - segment_length) // step
    window = np.hanning(segment_length)
    w_sq = np.sum(window**2)
    rho_sq_sum = 0.0
    for lag in range(1, m_segments):
        shift = lag * step
        if shift >= segment_length:
            break
        c = np.sum(window[:-shift] * window[shift:]) / w_sq
        rho_sq_sum += (1.0 - lag / m_segments) * (c**2)
    nu = 2.0 * m_segments / (1.0 + 2.0 * rho_sq_sum)
    return nu, m_segments


def compute_fft_psd(signal, dt, n_fft=None, window="boxcar"):
    """Compute one-sided Power Spectral Density (PSD) using a single FFT window.

    Returns frequencies [Hz], PSD [signal-units^2/Hz], and resolution df [Hz].
    """
    signal = np.asarray(signal, dtype=float)
    n = len(signal) if n_fft is None else int(n_fft)
    x = signal[:n] - np.mean(signal[:n])

    if window == "hann":
        w = np.hanning(n)
        u = np.mean(w**2)
        xw = x * w
    else:
        u = 1.0
        xw = x

    fs = 1.0 / dt
    X = np.fft.rfft(xw, n=n)
    psd = (np.abs(X)**2) / (fs * n * u)
    if len(psd) > 2:
        psd[1:-1] *= 2.0  # One-sided conservation of energy

    freqs = np.fft.rfftfreq(n, d=dt)
    df = freqs[1] - freqs[0]
    return freqs, psd, df


def compute_welch_psd(signal, dt, segment_length=512, overlap=0.5, n_fft=None):
    """Compute one-sided PSD using Welch's averaged modified periodogram.

    Returns frequencies [Hz], PSD [signal-units^2/Hz], df [Hz], and scalar
    equivalent degrees of freedom. Raises ValueError if no full segment fits.
    """
    signal = np.asarray(signal, dtype=float)
    n_total = len(signal)
    if n_fft is None:
        n_fft = segment_length

    step = int(round(segment_length * (1.0 - overlap)))
    window = np.hanning(segment_length)
    u = np.mean(window**2)
    fs = 1.0 / dt

    spectra = []
    for start in range(0, n_total - segment_length + 1, step):
        seg = signal[start:start + segment_length]
        seg_detrend = seg - np.mean(seg)
        X = np.fft.rfft(seg_detrend * window, n=n_fft)
        psd = (np.abs(X)**2) / (fs * segment_length * u)
        if len(psd) > 2:
            psd[1:-1] *= 2.0
        spectra.append(psd)

    if not spectra:
        raise ValueError("Signal length shorter than segment length.")

    avg_psd = np.mean(spectra, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    df = freqs[1] - freqs[0]
    nu, _ = welch_degrees_of_freedom(n_total, segment_length, overlap)
    return freqs, avg_psd, df, nu


def calculate_wave_parameters(freqs, psd, df, f_min=0.05, f_max=0.50):
    """Compute spectral moments and bulk wave parameters in a target band.

    Moments: m_n = sum( f^n * S(f) * df )
    Parameters:
      - Hm0 = 4 * sqrt(m0)
      - Tp = 1 / f_peak (peak period in band)
      - Tm01 = m0 / m1
      - Tm02 = sqrt(m0 / m2)

    Returns (Hm0, Tp, Tm01, Tm02), or four NaNs when the band is unusable.
    """
    mask = (freqs >= f_min) & (freqs <= f_max)
    f_band = freqs[mask]
    s_band = psd[mask]

    if len(f_band) < 2 or np.sum(s_band) <= 0:
        return np.nan, np.nan, np.nan, np.nan

    m0 = np.sum(s_band) * df
    m1 = np.sum(f_band * s_band) * df
    m2 = np.sum((f_band**2) * s_band) * df

    hm0 = 4.0 * np.sqrt(m0)
    f_peak = f_band[np.argmax(s_band)]
    tp = 1.0 / f_peak if f_peak > 0 else np.nan
    tm01 = m0 / m1 if m1 > 0 else np.nan
    tm02 = np.sqrt(m0 / m2) if m2 > 0 else np.nan

    return hm0, tp, tm01, tm02

def _regularized_gamma_p(shape, value):
    """Return the regularised lower incomplete gamma function P(shape, value)."""
    if value <= 0.0:
        return 0.0

    log_scale = -value + shape * math.log(value) - math.lgamma(shape)
    if value < shape + 1.0:
        term = total = 1.0 / shape
        for index in range(1, 201):
            term *= value / (shape + index)
            total += term
            if abs(term) <= abs(total) * 1e-14:
                break
        return total * math.exp(log_scale)

    # Continued fraction for Q(shape, value), then P = 1 - Q.
    tiny = np.finfo(float).tiny
    b = value + 1.0 - shape
    c = 1.0 / tiny
    d = 1.0 / max(b, tiny)
    fraction = d
    for index in range(1, 201):
        coefficient = -index * (index - shape)
        b += 2.0
        d = max(coefficient * d + b, tiny)
        c = max(b + coefficient / c, tiny)
        d = 1.0 / d
        change = d * c
        fraction *= change
        if abs(change - 1.0) <= 1e-14:
            break
    return 1.0 - math.exp(log_scale) * fraction


def _chi_square_quantile(probability, degrees_of_freedom):
    """Return a chi-square quantile without a SciPy dependency."""
    if not 0.0 < probability < 1.0:
        raise ValueError("significance_probability must be strictly between 0 and 1")

    shape = degrees_of_freedom / 2.0
    lower, upper = 0.0, max(degrees_of_freedom, 1.0)
    while _regularized_gamma_p(shape, upper / 2.0) < probability:
        upper *= 2.0
    for _ in range(100):
        midpoint = (lower + upper) / 2.0
        if _regularized_gamma_p(shape, midpoint / 2.0) < probability:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2.0


def _welch_degrees_of_freedom(signal_size, segment_length, overlap):
    """Return Welch's equivalent degrees of freedom for Hann windows."""
    step = max(1, int(round(segment_length * (1.0 - overlap))))
    segment_count = 1 + (signal_size - segment_length) // step
    window = np.hanning(segment_length)
    window_energy = np.dot(window, window)
    overlap_term = 0.0
    for lag in range(1, segment_count):
        offset = lag * step
        if offset >= segment_length:
            break
        correlation = np.dot(window[:-offset], window[offset:]) / window_energy
        overlap_term += (1.0 - lag / segment_count) * correlation ** 2
    return 2.0 * segment_count / (1.0 + 2.0 * overlap_term)


def calculate_wave_spectrum(signal,dt,TOTAL_DEPTH,SENSOR_DEPTH,
                            resolution,
                            Tmin=1,
                            Tmax=20,
                            spectral_method="welch",
                            depth_correction="True",
                            fcut_method="correction",
                            tail_method="cutoff",
                            nfft=256,
                            overlap=0.5,
                            significance_probability=0.95,
                            hmin=0.1,
                            noise_factor=10,
                            window="boxcar",
                            wall_correction=False,
                            wall_dist=0,
                            ):
    """Estimate a band-limited pressure spectrum with optional corrections.

    ``signal`` is the sampled pressure series, ``dt`` is seconds per sample,
    depths are metres, and ``resolution`` is pressure resolution. Returns the
    corrected PSD, matching frequencies, frequency spacing, and cutoff (None
    when no cutoff is selected).
    """


    # 1- Estiamtion of the spectrum
    if spectral_method=="welch":
        # Welch
        freq, psd, df, degrees_of_freedom = compute_welch_psd(signal, dt, segment_length=nfft, overlap=overlap)
    elif spectral_method=="fft":
        # FFT Raw (Boxcar)
        freq, psd, df = compute_fft_psd(signal, dt, n_fft=nfft, window=window)
        degrees_of_freedom = 2.0

    Nf=len(freq)
    n_fmax = int(Nf * dt / Tmin)
    n_fmin = int(np.floor(Nf * dt / Tmax))

    if np.ndim(degrees_of_freedom) == 0:
                chi_square_critical = _chi_square_quantile(
                    significance_probability, degrees_of_freedom
                )
    else:
        chi_square_critical = np.array([
            _chi_square_quantile(significance_probability, dof)
            for dof in degrees_of_freedom
        ])

    raw_significance_level = (resolution ** 2 * chi_square_critical /2)

    # 2- Computation of the Linear depth correction (if needed)

    wave_number=solve_dispersion_wavenumber(freq, TOTAL_DEPTH)
    if depth_correction:
        Kp = pressure_response_factor(wave_number,TOTAL_DEPTH, -SENSOR_DEPTH)
        correction = 1/Kp**2
        # 3- Compute the Cutoff frequency
        if fcut_method==None:
            f_cut=None

        else:
            if fcut_method == "above_sig":
                above_noise = np.flatnonzero(
                                psd[n_fmin:] >= raw_significance_level
                            )
                findex =above_noise[-1]+n_fmin-1
                f_cut=freq[findex]

            elif fcut_method == "correction":
                findex=np.where(1/Kp<=WATER_DENSITY*GRAVITY*hmin/(2*noise_factor*resolution))[0][-1]
                f_cut=freq[findex]


            # 4- Choose the high-frequncy tail of the spectrum
            if tail_method == "cutoff":
                correction[findex:] = 1.0
            elif tail_method == "steady":
                correction[findex:] = correction[findex]


    else:
        correction = np.ones_like(psd)
        f_cut=None

    if wall_correction:
        wall_factor = 1/(np.cos(wave_number* wall_dist)**2)
    else:
        wall_factor = np.ones_like(psd)


    spectrum=psd[n_fmin:n_fmax]*correction[n_fmin:n_fmax]*wall_factor[n_fmin:n_fmax]
    frequency=freq[n_fmin:n_fmax]
    return spectrum, frequency, df, f_cut




# ==============================================================================
# 3. Data Ingestion & Alignment
# ==============================================================================
def load_ciem_data(filepath, target_fs=4.0):
    """Load CIEM tabular data and stride-subsample from an assumed 40 Hz.

    Returns column headers, a numeric array, and the target sample interval.
    """
    with Path(filepath).open("r", encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            if line.strip() == "[Data]":
                break
        else:
            raise ValueError(f"[Data] section was not found in {filepath}")

        headers = [name for name in next(file).strip().split("\t") if name]
        rows = []
        for line in file:
            if line.strip():
                values = line.strip().split("\t")
                row = [float(v) if v.strip() else np.nan for v in values]
                rows.append(row[:len(headers)] + [np.nan] * max(0, len(headers) - len(row)))

    data = np.asarray(rows, dtype=float)
    orig_fs = 40.0
    downsample_factor = int(round(orig_fs / target_fs))
    data_down = data[::downsample_factor]
    dt = 1.0 / target_fs
    return headers, data_down, dt


def load_ona_allfiles(filepath):
    """Load ONA timestamps and sample arrays from a directory of DAT files.

    ``filepath`` contains ONA.TXT and numbered ONA<n>.DAT files. Returns valid
    parsed timestamps and the corresponding pressure-column arrays; missing
    files in the initial-file path are skipped with a message.
    """
    filename = filepath / "ONA.TXT"

    # Read all lines
    with open(filename, "r") as f:
        lines = f.readlines()

    # Every timestamp is the second line of each 4-line block
    timestamps = [
        lines[i + 1].strip()
        for i in range(0, len(lines), 4)
    ]

    time = pd.to_datetime(timestamps, format="%Y/%m/%d,%H:%M:%S")
    time_series=[]
    time_valid = []
    n_loop = 0
    for t, n in zip(time, range(len(time))):
        if n > 999:
            if n_loop == 0:
                ts_filename = filepath / f"ONA{n}.DAT"
                print(filename)
                data = np.loadtxt(ts_filename, delimiter=",")

            time_series.append(data[n_loop*1024:(n_loop+1)*1024, 1])
            time_valid.append(t)
            n_loop += 1
        else:
            ts_filename = filepath / f"ONA{n}.DAT"

            try:
                data = np.loadtxt(ts_filename, delimiter=",")
                time_series.append(data[:, 1])
                time_valid.append(t)

            except (OSError, FileNotFoundError):
                print(f"Could not open {ts_filename}")
                continue

    time = np.array(time_valid)

    return time, time_series

def density_scatter(
    x,
    y,
    ax=None,
    s=5,
    cmap='viridis',
    sort=True,
    **kwargs
):
    """
    Density-colored scatter plot.

    Parameters
    ----------
    x, y : array-like
        Data coordinates.
    ax : matplotlib axis, optional
    s : float
        Marker size.
    cmap : str
        Colormap.
    sort : bool
        Plot low-density points first.
    Returns the axes; non-finite coordinate pairs are omitted.
    """

    x = np.asarray(x)
    y = np.asarray(y)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)
    if sort:
        idx = z.argsort()
        x = x[idx]
        y = y[idx]
        z = z[idx]

    if ax is None:
        fig, ax = plt.subplots()

    sc = ax.scatter(
        x,
        y,
        c=z,
        s=s,
        cmap=cmap,
        **kwargs
    )

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('Density (KDE)')

    return ax

def percentage_density_scatter(
    x,
    y,
    bins=100,
    ax=None,
    s=5,
    cmap='viridis'
):
    """
    Scatter plot colored by percentage of points
    contained in the local 2D histogram bin.

    Color scale = % of total observations.
    Returns the axes and retained points' percentages of observations per bin.
    """

    x = np.asarray(x)
    y = np.asarray(y)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    N = len(x)

    # 2D histogram
    H, xedges, yedges = np.histogram2d(x, y, bins=bins)

    # Bin index of each point
    ix = np.clip(np.digitize(x, xedges) - 1, 0, H.shape[0]-1)
    iy = np.clip(np.digitize(y, yedges) - 1, 0, H.shape[1]-1)

    # Percentage of total points in the bin
    p = 100 * H[ix, iy] / N

    # Plot low-density points first
    order = np.argsort(p)

    if ax is None:
        fig, ax = plt.subplots()

    sc = ax.scatter(
        x[order],
        y[order],
        c=p[order],
        s=s,
        cmap=cmap
    )

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('% of observations in bin')

    return ax, p

def series_qc_flag(signal, num_sigma=5):
    """
    Quality control flag for a time series based on standard deviation.

    Parameters
    ----------
    signal : array-like
        Input time series.
    num_sigma : float
        Number of standard deviations to use as threshold.

    Returns
    -------
    bool
        True if the series passes QC, False otherwise.
    """
    signal = np.asarray(signal)
    if not np.all(np.isfinite(signal)):
        return False

    std_dev = np.std(signal)
    mean_val = np.mean(signal)

    # Check if any value is beyond the threshold
    if np.any(np.abs(signal - mean_val) > num_sigma * std_dev):
        return False

    return True

def high_pass_filter(signal, cutoff, dt, order=4):
    """
    Apply a zero-phase Butterworth high-pass filter to a time series.

    Parameters
    ----------
    signal : array_like
        Input time series.
    cutoff : float
        Period in seconds; the implemented cutoff frequency is 1/cutoff Hz.
    dt : float
        Sample interval in seconds.
    order : int, optional
        Filter order (default: 4).

    Returns
    -------
    filtered : ndarray
        High-pass filtered time series.
    """
    fs=1/dt
    cutoff_freq = 1/cutoff
    sos = butter(
        order,
        cutoff_freq,
        btype='highpass',
        fs=fs,
        output='sos'
    )

    return sosfiltfilt(sos, signal)
