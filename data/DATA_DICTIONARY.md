# Data dictionary — `ucda_coffee_exports.csv`

| Column | Type | Description |
|---|---|---|
| `financial_year_label` | int | UCDA financial-year label (July-June). `2015` = FY2014/15, ..., `2025` = FY2024/25. |
| `volume_million_60kg_bags` | float | National coffee export volume, in millions of 60 kg bags. |
| `value_usd_million` | float | National coffee export value, in millions of US dollars. |
| `price_usd_per_kg` | float | Derived: `value_usd_million * 1,000,000 / (volume_million_60kg_bags * 1,000,000 * 60)`. Cross-checked against UCDA's own published average export price per kilogram (agrees within a few US cents). |

## Source

Uganda Coffee Development Authority (UCDA), monthly and annual *Coffee Export Performance*
reports, FY2014/15-FY2024/25 (https://ugandacoffee.go.ug — see README.md for the full
citation). Volume and value are the two figures UCDA reports directly; price is derived,
not independently sourced, to avoid double-counting rounding error from two separate
UCDA series.
