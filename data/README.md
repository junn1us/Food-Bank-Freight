# One-week example

From the project root with the project Python environment active:

* `python prepare_census.py` verifies the shipped census data offline. `--refresh` retrieves the same release using system curl with TLS verification; use `--folder DIR` to compare a fresh extraction separately.

## Library interface (call in this order)

1. `config.load_config(path)` reads JSON and returns the checked dictionary. `config.validate_config(config)` rejects invalid settings, including probabilities that do not sum to one; it does not rescale them. `config.make_streams(seed)` returns a tuple of three independently spawned NumPy generators: population, planning, evaluation.
2. `data_io.load_inputs(folder)` returns a dictionary of DataFrames by CSV stem, `metadata` (parsed ACS JSON) and `hashes` (filename → SHA-256 of exact input bytes). IDs, FIPS and ISO dates are strings; measures, days and flags are numeric. Loading does not read a config. Omitted paths select the shipped config or data relative to the modules.
3. The caller must invoke `data_io.validate_inputs(data, config)` before sampling or planning. It checks the current frames, source provenance and cross-table constraints; on success it sets `data['penalty_limit']` and returns the same dictionary. `data_io.prepare_census(raw)` takes the ACS leaves DataFrame and returns the three-column household weight table below.
4. `data_io.assign_households(inputs, population)` takes a DataFrame with an `area` column and unique index `H001`, `H002`, … (any row order). It sets household facility areas in memory and returns a population copy with the same index and a `bank_connected` column. It does not derive customer reachability.
5. `data_io.write_run_manifest(folder, config, inputs)` writes the manifest and returns its `Path`. It records the UTC timestamp, effective config and canonical config hash, input hashes, ACS metadata, and a `versions` mapping for Python, NumPy, pandas, SciPy and pytest.

## Schema

| CSV | Columns | Contract |
|---|---|---|
| items | category, storage_units_per_kg, expiry_day | One row per category; expiry starts at 1; values above 7 permit carryover. |
| donations | category, day, kg | One total per supplied category/day, nonnegative; no positive receipts after expiry. |
| facilities | node, node_type, area, storage_capacity | Unique ID; bank, disposal, pickup or household; county FIPS or household-only `synthetic` sentinel. |
| service_methods | node, day, method | Exactly one offered method per service node/day. |
| connectivity | household, node, method, reachable | Explicit 0/1 for each customer and shared offer or own delivery; independent of bank links. |
| bank_connectivity | node, bank_connected | Exactly one 0/1 flag per non-bank node, including disposal. |
| staff | staff, qualified | Unique ID and 0/1 flag. |
| shifts | day, date | Days 1–7 in order, contiguous YYYY-MM-DD dates beginning at week_start. |
| occasions | day, festival | One 0/1 flag per day. |
| handling | node, day, kg_per_day | Nonnegative handling limit per service node/day. |
| acs_leaves | area, county, 13 B11016 estimate IDs | One county per row; no totals, subtotals or margins of error. |
| acs_households | area, household_size, count | Sampling weights: seven size bins per county, estimated households rather than people. |
| census | area, county, household_size, households | Provenance copy, reconciled with ACS leaves and the sampling table. |

Operational data and config values are synthetic, not Campus Cupboard measurements. Category IDs are `grains_starches`, `vegetables`, `fruit`, `protein_foods`, `dairy_alternatives`, and `prepared_meals`. `0` is the Albany bank and `d` is disposal; neither is a customer service node. `P01` offers pickup on days 1–5 and curbside on days 6–7. A customer needs both a reachable customer link and an offer on the selected day. For example, `H002` can use curbside but not ordinary pickup. `H003` has a bank link but no customer delivery access. `H004` has no reachable customer links at all. Only day 6 is a festival.

## Census source and interpretation

U.S. Census Bureau, ACS **2020–2024 five-year estimates**, B11016, *Household Type by Household Size*, universe: households, retrieved through Census Reporter. See `acs_metadata.json` for the exact URL, retrieval time and three SHA-256 digests. The extract retains only family cells 003–008 (sizes 2–7+) and nonfamily cells 010–016 (sizes 1–7+). Preparation checks them against both subtotals and the grand total, then sums family and nonfamily estimates within size. Size 7 means **seven or more**; the demo uses seven as a lower-bound approximation. County FIPS: 36001 Albany, 36083 Rensselaer, 36091 Saratoga, 36093 Schenectady (all New York). Sampling weights are the joint county/size household counts. No individual household is a census record.
