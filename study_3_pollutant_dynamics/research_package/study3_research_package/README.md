# Study 3 research package

Canonical deliverable: `outputs/study3_final_research_report.md`. The searchable master reference table is `outputs/master_parameter_reference.csv` (403 rows). This package supersedes the earlier separate draft report, quantitative supplement, and follow-up brief.

## Contents

- `outputs/`: final report, master table, current supporting and derived datasets, and the NOAA Storm Events processing script.
- `work/`: processing scripts and source extracts used for sector emissions, regional GDP, capex, and geophysical event counts.
- `work/SAGDP.zip` and the extracted CSV are both included because one regional aggregation script reads the ZIP while other scripts use the CSV.

The obsolete `sector_emission_intensities.csv` proxy table is excluded; use `sector_emission_intensity_comparable.csv`. Unused intermediate drafts and the unrelated 50 MB USEEIO workbook are excluded.

## Reproduction

Run scripts from the package root. Dependencies include Python, `pandas`, `openpyxl`, and `requests` (for NOAA retrieval); the original workspace's `openpyxl` copy is not bundled, so install it in a normal Python environment. The NOAA retrieval script queries the public HazEL API and requires internet access. `finalize_quant_data.py` has an original workspace-specific output path and must be changed to the package `outputs/` path before execution. The report documents definitions, transformations, arithmetic checks, citations, and assumptions. Derived CSVs retain source links and coverage notes.

NOAA geophysical counts are archived records under database-specific inclusion rules, not exposure-adjusted rates. Earthquake, tsunami, and volcano selection criteria differ. Agricultural nitrate evidence distinguishes modeled leaching from surface runoff. Lead compounds are kept separate from elemental lead; reported compound mass is not an elemental-Pb equivalent.

## Catastrophe scenario convention

The catastrophe trigger is **1% per simulation episode**, a synthetic design assumption. It is not an annual probability. Conditional hazard-type and regional distributions are separate allocations and are not used to infer the trigger.
