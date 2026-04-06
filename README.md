# 🌿 ECO-VISION: BANGLADESH

**Satellite-based natural capital valuation platform for 64 Bangladesh districts**

> NDVI · NPP · Ecosystem Services · Future Predictions · 1990–2040

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)

---

## 🚀 Features

- **Raster-driven NDVI analysis** — Upload multi-year GeoTIFF files, auto-extracted by year from filename
- **OpenStreetMap base map** (via Folium) with district markers and popup stats
- **Interactive Plotly charts** — NDVI trend, carbon revenue bar chart, ecosystem pie, anomaly gauge
- **Polynomial regression** with confidence bands for NDVI prediction up to 2040
- **Ecosystem valuation** — carbon credits, land cover services, climate regulation (in Crore BDT)
- **NDVI Anomaly Z-score** detection with alerts
- **NPP calculation** using CASA model (PAR + FPAR + LUE)
- **CSV downloads** — time series, raster stats, future predictions, complete analysis
- **64 districts** across 8 divisions of Bangladesh

---

## 📋 Requirements

```
Python >= 3.9
```

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 🖥️ Local Run

```bash
git clone https://github.com/YOUR_USERNAME/eco-vision-bangladesh.git
cd eco-vision-bangladesh
pip install -r requirements.txt
streamlit run app.py
```

Open browser at `http://localhost:8501`

---

## 📂 File Naming Convention

Upload NDVI raster files (`.tif` / `.tiff`) with a **4-digit year in the filename**:

| ✅ Valid | ❌ Invalid |
|---|---|
| `ndvi_2015.tif` | `raster_january.tif` |
| `Dhaka_NDVI_2018.tif` | `ndvi_data.tif` |
| `2020_district_ndvi.tiff` | `my_raster.tiff` |
| `district_2012_ndvi.tif` | `ndvi15.tif` |

> At least **5 files with unique years** are required to run analysis.

---

## 🌐 Deploy on Streamlit Community Cloud

1. Fork this repository to your GitHub account
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **"New app"**
4. Select your forked repo, branch `main`, and file `app.py`
5. Click **Deploy** — done!

> ⚠️ Note: `rasterio` requires GDAL. Streamlit Cloud supports it natively via `requirements.txt`.

---

## 🔬 Methodology

| Component | Method |
|---|---|
| NDVI | Mean of valid pixels (0–1) from uploaded GeoTIFF |
| PAR | Solar radiation model (DOY, latitude, elevation, ea, kt) |
| FPAR | FPAR = –0.168 + 1.24 × NDVI (clipped 0.1–0.95) |
| NPP | CASA model: NPP = LUE × FPAR × PAR (LUE = 1.8) |
| Carbon | NPP → C tons/ha × area × carbon price × BDT rate |
| Land Cover | Statistical thresholds (mean ± σ) on NDVI |
| Anomaly | Z-score relative to historical NDVI series |
| Prediction | Polynomial regression (degree 2) |

---

## 📊 Ecosystem Coefficients (Tk/ha/year)

| Land Cover | Coefficient |
|---|---|
| Wetland | 14,785 |
| Dense Vegetation | 969 |
| Vegetation | 232 |
| Cropland | 92 |
| Urban | 0 |

---

## 📁 Project Structure

```
eco-vision-bangladesh/
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── .streamlit/
    └── config.toml      # Streamlit theme config (optional)
```

---

## 🗺️ Districts Covered

All **64 districts** across **8 divisions**:
Dhaka · Chattogram · Khulna · Rajshahi · Rangpur · Mymensingh · Sylhet · Barishal

---

## 📜 License

MIT License — free to use, modify, and distribute.

---

*"Protect vegetation = Protect income"* 🌿
