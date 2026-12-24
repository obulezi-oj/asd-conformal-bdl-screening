# Calibrated Uncertainty & Equity-Aware Conformal Prediction for Autism Spectrum Disorder (ASD) Screening

**Author:** Dr. O. J. Obulezi  
**Language:** R (`torch`, `ranger`, `glmnet`, `iml`, `tidyverse`, `pROC`)  
**Script:** `script for ASD analysis.R`

## Overview

This repository provides a fully reproducible, **100% live-API R pipeline** for Autism Spectrum Disorder (ASD) screening under realistic, incomplete first-stage assessment conditions. It integrates individual-level screening records from the **UCI Machine Learning Repository** with country-level macroeconomic and health-system indicators from the **World Bank Open Data API**, trains classical and Bayesian Deep Learning (BDL) classifiers, and wraps predictions in **Global** and **sex-stratified Mondrian Conformal Prediction** sets.

To prevent trivial deterministic leakage (where summing all 10 binary AQ-10 items yields an artificial $\text{AUROC} = 1.00$), the pipeline evaluates models on a **partial AQ-10 item subset (`a1_score`–`a5_score`)** combined with demographic, clinical, and country-level diagnostic capacity covariates.

## Key Features

1. **Automated Live Data Ingestion (No Local Files Required):**
   - Downloads and parses the *Autism Screening Adult* dataset ($N = 704$) directly from the UCI Machine Learning Repository archive using a pure-R ARFF parser (no Java/`RWeka` dependency).
   - Caches data locally and automatically maps both canonical and raw `x_attribute_*` column names.
2. **World Bank Open Data Enrichment:**
   - Dynamically fetches the latest available country-level indicators (2018–2024):
     - Physicians density (`SH.MED.PHYS.ZS`)
     - GDP per capita (`NY.GDP.PCAP.KD`, log-transformed as $\log(1 + \text{GDP}_{\text{pc}})$)
     - Current health expenditure as % of GDP (`SH.XPD.CHEX.GD.ZS`)
3. **Model Benchmarking Suite (60 / 20 / 20 Train / Calibration / Test Split):**
   - Logistic Regression (`stats::glm`)
   - Elastic Net (`glmnet::cv.glmnet`, $\alpha = 0.5$)
   - Random Forest (`ranger::ranger`, 500 trees, probability mode)
   - **5-Seed PyTorch BDL Ensemble** (`BayesASDNet` with LayerNorm, GELU, and MC Dropout $p = 0.25$; $T = 20$ stochastic passes per seed)
4. **Distribution-Free & Equity-Aware Conformal Prediction ($\alpha = 0.10$):**
   - Computes both **Global** and **sex-stratified Mondrian** conformal prediction sets using the nonconformity score $s = 1 - P(\text{true class})$.
   - Evaluates empirical coverage and mean prediction set size across biological sex (`Female` vs. `Male`).
5. **Explainability & Publication Outputs:**
   - Computes model-agnostic permutation feature importance (`iml::FeatureImp`, cross-entropy loss, 5 repetitions).
   - Exports CSV tables and 300 DPI `ggplot2` figures styled with the `Lancet` palette (`ggsci`).

## Repository Structure

When executed, the script creates the following directory structure:

```text
ASD_study/
├── script for ASD analysis.R
├── data/
│   └── 01_asd_api_cache/
│       ├── uci_asd_adult_clean.csv
│       └── wb_global_asd_context.csv
└── asd_conformal_bdl_outputs/
    ├── tables/
    │   ├── Table_01_ASD_Model_Benchmarks.csv
    │   ├── Table_02_Mondrian_Coverage_By_Sex.csv
    │   └── Table_03_IML_Feature_Importance.csv
    └── figures/
        ├── Fig_01_ASD_Benchmarks_AUROC.png
        ├── Fig_02_ASD_Conformal_Equity_By_Sex.png
        └── Fig_03_ASD_IML_Importance.png
