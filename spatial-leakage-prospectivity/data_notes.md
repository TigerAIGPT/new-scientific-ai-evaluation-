# Data notes — spatial-leakage study

_Last updated: 2026-12-08_

## Dataset: Lachlan Fold Belt porphyry Cu–Au prospectivity benchmark

- **Product**: Supplementary datasets for Heidari, E., Farahbakhsh, E., Shirmard, H., Kohlmann, F., Blevin, P., & Müller, R. D. (2025), *Machine Learning Framework for Prospectivity Mapping of Porphyry Mineralisation in New South Wales, Australia* (EarthByte, University of Sydney).
- **Record**: Zenodo record 15080948 — **DOI 10.5281/zenodo.15080948**, URL https://zenodo.org/records/15080948. **License: CC-BY-4.0** (per record metadata). Companion code: GitHub `EarthByte/MPM_Lachlan_Porphyry` v1.0.1.
- **File used**: `Datasets.zip` (245,875,074 bytes; downloaded 2026-12-07 from the record's file endpoint; 170 files, ~1.11 GB uncompressed). The companion code archive (`EarthByte/MPM_Lachlan_Porphyry-v1.0.1.zip`) was not needed.
- **Content**: a complete, published prospectivity evidential stack on one common grid frame, plus labels:
  - *Grids* (Geoscience Australia AWAGS 2019 national grids and derived products): magnetics (TMI, RTP, 1VD/0.5VD, analytic signal, enhancements, upward continuations), gravity (complete spherical Bouguer anomaly, free-air, isostatic residual, derivatives, tilt), radiometrics (K, eTh, eU concentrations and ratios, dose), a geoid DEM, and ASTER geoscience index products (ferric oxide, AlOH, silica, kaolin, etc.).
  - *Labels*: `Mineral Occurrences/porphyry.shp` — 277 porphyry occurrence records for New South Wales (GSNSW occurrence attributes: occurrence ID, deposit name, district, status, commodities), point geometry in GDA94 lon/lat.
  - *Also in the archive (not used)*: NSW geology polygons/polylines (rock units, intrusions, faults/boundaries), seismic Vs cluster boundaries, state frames.

## Grid frame, sample, and target

- **Frame**: 1264 × 935 cells at 0.01° (≈1 km), CRS EPSG:4283 (GDA94); extent lon 141.005–153.635 °E, lat 37.502–28.162 °S (the New South Wales AWAGS frame). Individual rasters differ by at most one column, so every layer was sampled at master-frame cell centres through its own inverse affine transform (no index stacking assumed).
- **Sample**: cells with a complete 17-layer core stack (magnetics + gravity + radiometrics + DEM; nodata fills −99999/−999999 removed): **741,238 cells** (62.7 % of the frame; the remainder is ocean / outside-NSW / unsurveyed). The 4 ASTER layers are missing in only 0.15 % of sampled cells and are median-imputed within each training fold.
- **Target**: a cell is positive if ≥ 1 of the 277 occurrence points falls inside it → **203 positive cells** (prevalence 0.027 %). All 277 points fall inside the frame, and all 203 positive cells have complete core data.
- **Features (21)**: `dem`; magnetics `mag_tmi`, `mag_tmi_1vd`, `mag_rtp`, `mag_rtp_1vd`, `mag_rtp_as`; gravity `grav_cscba`, `grav_cscba_1vd`, `grav_cscba_tilt`, `grav_fa`; radiometrics `rad_k`, `rad_th`, `rad_u`, `rad_thk`, `rad_uk`, `rad_uth`, `rad_u2th`; ASTER `ast_ferric`, `ast_aloh`, `ast_silica`, `ast_kaolin`. All are as-published grid products (including published derivatives/ratios); no additional feature engineering.
