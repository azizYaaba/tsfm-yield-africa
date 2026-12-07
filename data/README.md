# Data

| File | Content |
|---|---|
| `experiment_targets_v1.2.parquet` | One row per administrative unit (`fnid`) × crop (`product`) × `season_name` × `harvest_year`: official yield (t/ha), area, production, quality flag. Built from HarvestStat-Africa v1.2 by `build_targets.py` (satellite era, 2001 onward; production systems collapsed to one row). The EO columns in this file are empty placeholders; the benchmark does not read them. |
| `predictors_scalar_byLead_v1.2.parquet` | Seven season-aggregate Earth-observation scalars per unit-season (MODIS NDVI mean/max, CHIRPS precipitation total and anomaly, ERA5 2 m temperature and reference evapotranspiration, soil moisture), aggregated over each unit's polygon from planting to 3 / 2 / 1 / 0 months before harvest (`lead_months`). Used only by the covariate experiments. |
| `build_targets.py` | Script that produced the target table from the HarvestStat-Africa CSV (kept for provenance; it expects `public/hvstat_africa_data_v1.2.csv`, which is not redistributed here). |

## Source and license

Yields come from **HarvestStat-Africa v1.2** (https://github.com/HarvestStat/HarvestStat-Africa),
distributed under the MIT License on GitHub and CC0 1.0 on Dryad (doi:10.5061/dryad.vq83bk42w).
Please cite:

> Lee, D., Anderson, W., Chen, X., et al. (2025). HarvestStat Africa – Harmonized Subnational Crop
> Statistics for Sub-Saharan Africa. *Scientific Data* 12, 690. https://doi.org/10.1038/s41597-025-05001-z

These yields are official *estimates* compiled from the FEWS NET Data Warehouse and national
agencies; see the dataset paper for their known limitations.
