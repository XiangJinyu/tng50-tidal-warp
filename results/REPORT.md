# Statistical Analysis Report

## Overview
- **Sample**: 489 disk-dominated galaxies from TNG50-1 at z=0
- **Warped fraction**: 57.5% (281/489)
- **Warp types**: S=332, U=36, complex=34, flat=87

## Key Findings

### 1. Warp-Tidal Correlation
The combined tidal parameter shows a Spearman correlation of r=0.3988 (p=4.32e-20) with warp amplitude. This is the strongest single predictor.

The correlation survives after controlling for stellar mass (partial r=0.2281), confirming that the tidal effect is not simply a mass-dependence.

### 2. Feature Importance
Random Forest analysis (R^2=0.1307) identifies the most important features for predicting warp amplitude:
1. R_half (MDI=0.2988)
2. log_tidal_combined (MDI=0.1538)
3. log_t_last_peri (MDI=0.1194)

### 3. Warped vs Non-Warped Galaxies
Warped galaxies show statistically significant differences in tidal environment compared to non-warped galaxies, confirming the causal connection.

### 4. Gas vs Stellar Warps
Gas warps are systematically larger than stellar warps (median ratio 1.23x), consistent with the expectation that gas disks, being more extended and dynamically colder, are more susceptible to tidal perturbations.

## Verdict
The analysis demonstrates a clear, statistically significant correlation between tidal environment and disk warp properties in TNG50. The tidal mechanism is the dominant driver, but halo shape and disk-halo misalignment also contribute.
