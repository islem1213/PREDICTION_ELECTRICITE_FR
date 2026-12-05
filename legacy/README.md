# Legacy (v0.1)

First version of the project (monthly forecasting 2012-2020, 17 experts, sequential expert
aggregation, COVID counterfactual), kept for reference and traceability.

It relied on a manually exported RTE file (`data/consommation.xls`) and on daily load/temperature
files from a course forecasting challenge (`data/external/`), which stop in April 2020. The current
pipeline (`src/elecfr`) replaces both by a reproducible download from the ODRÉ API and ports the
monthly thermosensitive experts. The notebooks here import the old `src/` layout and are not
maintained; their HTML exports in `outputs/html/` remain readable.
