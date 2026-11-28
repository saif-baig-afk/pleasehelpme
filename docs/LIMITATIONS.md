# Limitations (to state in the viva)
1. OTP is aggregated (airport/airline-month), not flight-level arrival delay. `ARR_DELAY_MINUTES` is not modelled.
2. The Hugging Face dataset contains schedules only; it supplies activity features, never delays.
3. Delay-reason data is annual and airline-level; it is analysed separately and not repeated onto monthly rows.
4. Not every state/airport has OTP observations; coverage tables and maps show exactly what exists.
5. Open-Meteo is gridded reanalysis at airport coordinates, not runway observations. Predictive models use prior-year same-month climatology, not the actual weather of the month being predicted.
6. Observational regression: coefficients are associations. Contemporaneous variables (traffic, cancellations, weather) are used for *explanation* in Phase 1 only.
7. DGCA-reported OTP definitions/thresholds (e.g. 15 minutes) can change over time; check the footnotes of each report.
8. Airport composition in the sample can change across months, so national monthly means partly reflect which airports are reported.
