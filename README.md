# Hariken

**Bangladesh load shedding forecast.** A hariken is the lantern people light when the power goes out.

A free website that predicts national load shedding in Bangladesh, hour by hour, for any date up to a year ahead.

- `forecast.py` collects the latest readings and weather, makes the predictions, scores past ones and writes the data files in `site/`.
- `site/` is the website. `model/` is Chronos-2 trained on hourly load shedding, temperature and humidity.
- `.github/workflows/update.yml` runs everything at 9:11 PM, 6:11 AM and 8:11 AM Bangladesh time and puts the site online. It costs nothing on a public repository.

Run it yourself: `pip install -r requirements.txt`, `python forecast.py`, then `python -m http.server -d site`.

Readings: Power Grid Bangladesh PLC. Weather: Open-Meteo (CC BY 4.0), free for non-commercial use, so the site must not carry ads. Model: amazon/chronos-2 (Apache 2.0), fine-tuned.
