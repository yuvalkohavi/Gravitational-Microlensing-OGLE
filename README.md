# Gravitational Microlensing: The Limits of Light-Curve Modeling

## Abstract

We analyze two gravitational microlensing events using OGLE-IV photometric data. The event parameters are estimated using weighted least squares and grid search, with uncertainties obtained through bootstrap resampling. We also examine the effect of blending on the fitted parameters of OGLE-2019-BLG-1305. The code produces numerical results, light curves, residuals and parameter distributions.

## Files

| File | Description | Inputs | Outputs / use |
|---|---|---|---|
| `microlensing_analysis.py` | Main analysis | Both `.dat` files | Fit parameters, uncertainties, chi-squared and plots |
| `phot_1331.dat` | Event 1331 photometry | OGLE-IV EWS | Analysis data |
| `phot_1305.dat` | Event 1305 photometry | OGLE-IV EWS | Analysis data |
| `requirements.txt` | Python dependencies | pip | Required libraries |
| `data_sources.txt` | Original data links | OGLE-IV EWS | Data sources |
| `README.md` | Repository overview | — | Running instructions |
| `.gitignore` | Python ignore rules | — | Excludes local cache and environment files |
| `figures/lightcurve_1331.png`, `figures/lightcurve_1305.png` | Light curves and residuals | Photometry and fitted models | Figure 1 |
| `figures/corner_1331.pdf`, `figures/corner_1305.pdf` | Joint parameter distributions | Bootstrap samples | Figures 2 and 3, respectively |
| `figures/blending.pdf` | Blending comparison for 1305 | Both fitted models | Figure 4 |
| `figures/bootstrap_1331.png`, `figures/bootstrap_1305.png` | Parameter histograms | Bootstrap samples | Figure 5 |

## Running the analysis

Run these commands from the repository folder:

```bash
python -m pip install -r requirements.txt
python microlensing_analysis.py
```

The script runs 3,000 bootstrap fits per event with a fixed random seed of 42. Close each plot window to continue. Results are printed in the terminal and generated plots are saved in the repository folder. The archived graphics in `figures/` include the final manuscript layout and presentation adjustments, so regenerated plots may differ visually.
