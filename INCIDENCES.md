# Review incidences

These are investigation notes, not fixes. No executable behavior was changed
to resolve them; validate against instrument specifications and reference
measurements before changing scientific calculations.

| Location | Observation and evidence | Potential impact | Confidence |
|---|---|---|---|
| `depth_estimation` — units | The function converts `pressure` by 100 for `units="hPa"`, by 10000 for `units="dBar"`, and otherwise leaves it unchanged. It always converts `atm_pressure` by 100, so that argument is effectively assumed to be hPa regardless of `units`. | Callers may assume the `units` selector applies to both pressure inputs and get biased depth. | High for observed conversions; intended interface needs confirmation. |
| `depth_estimation` — return shape | The function applies `np.mean(pressure)` and returns a scalar even for array input. | Callers expecting one depth per input measurement may receive a single aggregate instead. | High. |
| `calculate_wave_spectrum` | The current `raw_significance_level` expression divides by 2 rather than by the preceding degrees-of-freedom value. In `fcut_method="correction"`, `np.where(...)[0][-1]` assumes at least one match. | Significance threshold may not match the selected estimator; empty matches raise `IndexError`. | High for observed code; scientific threshold intent unverified. |
| `high_pass_filter` | The function passes `1/cutoff` as the Butterworth frequency, so `cutoff` behaves as a period in seconds, not a frequency in Hz. | Callers supplying a frequency may filter at an unintended cutoff. | High. |
| `load_ona_allfiles` | For indices above 999, one DAT file is loaded only when `n_loop == 0`, then successive 1024-row slices are appended. There is no bounds check and the special branch has no missing-file handling. | Incomplete or misaligned series may result if file/block counts differ from assumptions. | Medium; actual file layout determines whether this path is valid. |
| `wave_functions.py` | No credentials, personal identifiers, or other clearly privacy-sensitive values were found in this target module during this review. | No specific privacy exposure identified in the reviewed file. | Medium; limited to the scoped source file and this inspection. |
