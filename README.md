# Hariken

**Bangladesh load shedding forecast.** A hariken is the lantern people light when the power goes out.

A free website that predicts national load shedding in Bangladesh, hour by hour, for any date up to a year ahead, and splits the evening prediction between nine power regions for the coming week.

- `forecast.py` collects the latest readings and weather, makes the predictions, scores past ones and writes the data files in `site/`.
- `site/` is the website. `model/` is Chronos-2 trained on hourly load shedding, temperature and humidity.
- `regions_model.json` holds how past shortages of each size were shared between the regions, and each region's usual evening demand by month. `forecast.py` uses it to write `site/regions.json`. `site/regions_past.json` holds test predictions for past days.
- `.github/workflows/update.yml` runs everything at 9:11 PM, 6:11 AM and 8:11 AM Bangladesh time and puts the site online. It costs nothing on a public repository.

Run it yourself: `pip install -r requirements.txt`, `python forecast.py`, then `python -m http.server -d site`.

Readings: Power Grid Bangladesh PLC. Weather: Open-Meteo (CC BY 4.0), free for non-commercial use, so the site must not carry ads. Regional figures: Bangladesh Power Development Board daily reports, via https://doi.org/10.17632/yp5y4thtfm.1 (CC BY 4.0, with one block of dates corrected) to 3 August 2026 and a public copy after that. Model: amazon/chronos-2 (Apache 2.0), fine-tuned.
