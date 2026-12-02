# Processed data for demonstration

## Files

- `minute_data.parquet` - the complete processed MetroPT-3 dataset used by the dashboard: 254,225 one-minute observations.
- `processed_data_showcase.csv` - a spreadsheet-friendly subset for viva/demo use: representative rows from train, validation, test, and context around every documented failure event.

## What processing was performed

The original approximately 10-second readings were timestamp-parsed, deduplicated, chronologically sorted, and aggregated into one-minute bins. Analogue sensors use the mean within each minute; digital sensor variables use their mean (duty cycle). Gaps of five minutes or less were forward-filled; longer gaps were not invented and were dropped.

## Key columns

- `timestamp` (CSV only; the Parquet file stores it as its time index): processed one-minute observation time.
- Sensor columns such as `TP2`, `Oil_temperature`, and `Motor_current`: processed one-minute sensor values.
- `n_samples`: number of raw observations included in the one-minute bin.
- `y_fail`: 1 during a reported failure interval; otherwise 0.
- `y_warn`: 1 from the two-hour pre-failure warning horizon through the reported failure interval; otherwise 0.
- `event_id`: documented failure identifier (1-4), or 0 outside an event/warning window.
- `split`: chronological `train`, `val`, or `test` partition.

The full Parquet dataset is the authoritative model/dashboard input. The CSV is intentionally a readable demonstration subset, not a replacement for the complete data.
