# Input templates (you create these from the real source files - nothing is invented)

## 1. Performance data  ->  `data/raw/dgca_extracted/*.csv`   (REQUIRED, target-level data)
| column | required | notes |
|---|---|---|
| year | yes | e.g. 2024 |
| month | yes | 1-12 |
| airport_iata | yes | e.g. BLR |
| otp_pct | yes | 0-100, taken from DGCA monthly OTP tables |
| airline | no | blank/absent => "ALL" (airport-level OTP) |
| flights | no | scheduled/operated flights if reported |
| cancellation_rate_pct | no | from DGCA cancellation tables |

Keep the original PDFs in `data/raw/dgca_pdfs/`. Run `python scripts/extract_dgca_pdfs.py` to dump all PDF tables (with file + page numbers)
to `data/interim/dgca_pdf_tables_raw.csv`, then copy the verified values into the template. Record the PDF name/page in an extra `source_note` column.

## 2. Airport traffic  ->  `data/raw/manual/airport_traffic_*.csv`  (recommended)
`year, month, airport_iata, passengers` and/or `aircraft_movements` (AAI/DGCA via dataful.in). `airport_traffic` = passengers if present, else movements.

## 3. Delay reasons  ->  `data/raw/manual/delay_reasons_*.csv`  (optional, annual)
`year, airline, <one column per reason: passenger_baggage, ramp, technical, operational, reactionary, airport, weather, atc, misc>`.
Kept as a separate airline-year table; never merged onto monthly rows.
