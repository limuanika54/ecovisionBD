import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
import warnings
import math
import rasterio
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO
import folium
from streamlit_folium import folium_static
import base64

warnings.filterwarnings('ignore')

# ============================================
# PAGE CONFIG
# ============================================
st.set_page_config(
    page_title="ECO-VISION: BANGLADESH",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CSS
# ============================================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Calibri&display=swap');
    *, *::before, *::after { font-family: 'Calibri', Arial, sans-serif !important; }
    html, body, [class*="st-"] { font-family: 'Calibri', Arial, sans-serif !important; }

    .stApp { background-color: #000000; color: #E0E0E0; }
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: #0a0a0a; }
    ::-webkit-scrollbar-thumb { background: #1b5e20; border-radius: 4px; }

    .hero-header {
        background: linear-gradient(135deg, #0d2e0d 0%, #1a4a1a 40%, #0d3d0d 70%, #0a1f0a 100%);
        padding: 2.8rem 2rem 2.2rem; border-radius: 18px; color: #fff;
        text-align: center; margin-bottom: 2rem;
        border: 1px solid rgba(46,125,50,0.35);
        box-shadow: 0 8px 32px rgba(0,0,0,0.6), inset 0 1px 0 rgba(255,255,255,0.05);
        position: relative; overflow: hidden;
    }
    .hero-header::before {
        content: ''; position: absolute; top: -50%; left: -50%; width: 200%; height: 200%;
        background: radial-gradient(circle at 30% 40%, rgba(76,175,80,0.08) 0%, transparent 50%),
                    radial-gradient(circle at 70% 60%, rgba(129,199,132,0.06) 0%, transparent 40%);
        pointer-events: none;
    }
    .hero-header h1 { font-size: 2.4rem; font-weight: 700; letter-spacing: 2px; margin-bottom: 0.3rem; }
    .hero-header .subtitle { font-size: 1.1rem; color: #a5d6a7; font-weight: 400; }
    .hero-header .sub-subtitle { font-size: 0.9rem; color: #78a578; margin-top: 0.4rem; }

    .metric-card {
        background: linear-gradient(145deg, #0d2e0d, #143d14);
        padding: 1.4rem 1rem; border-radius: 14px; color: white; text-align: center;
        box-shadow: 0 6px 20px rgba(0,0,0,0.45); border: 1px solid rgba(46,125,50,0.25);
        transition: transform 0.2s, box-shadow 0.2s; margin-bottom: 0.5rem;
    }
    .metric-card:hover { transform: translateY(-2px); box-shadow: 0 10px 30px rgba(0,0,0,0.55); }
    .metric-card h3 { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1.2px; color: #a5d6a7; margin-bottom: 0.5rem; }
    .metric-card h2 { font-size: 1.9rem; font-weight: 700; margin: 0.2rem 0; color: #fff; }
    .metric-card p { font-size: 0.82rem; color: #81c784; margin: 0.2rem 0; }
    .metric-card small { font-size: 0.72rem; color: #66bb6a; }

    .warning-box { background: linear-gradient(135deg, #1a1200, #2a1f00); padding: 1rem 1.2rem; border-left: 5px solid #ff9800; border-radius: 10px; margin: 1rem 0; color: #ffe0b2; }
    .warning-box h4 { color: #ffb74d; margin-bottom: 0.3rem; }
    .success-box { background: linear-gradient(135deg, #0d2e0d, #0a220a); padding: 1rem 1.2rem; border-left: 5px solid #4caf50; border-radius: 10px; margin: 1rem 0; color: #c8e6c9; }
    .success-box h4 { color: #81c784; margin-bottom: 0.3rem; }
    .info-box { background: linear-gradient(135deg, #0d1a2e, #0a1522); padding: 1rem 1.2rem; border-left: 5px solid #2196f3; border-radius: 10px; margin: 1rem 0; color: #bbdefb; }
    .info-box h4 { color: #64b5f6; margin-bottom: 0.3rem; }
    .error-box { background: linear-gradient(135deg, #2e0d0d, #220a0a); padding: 1rem 1.2rem; border-left: 5px solid #f44336; border-radius: 10px; margin: 1rem 0; color: #ffcdd2; }
    .error-box h4 { color: #e57373; margin-bottom: 0.3rem; }

    .section-header { font-size: 1.35rem; font-weight: 700; color: #e8f5e9; margin: 1.5rem 0 0.8rem; padding-bottom: 0.5rem; border-bottom: 2px solid rgba(46,125,50,0.3); }
    .green-divider { height: 1px; background: linear-gradient(90deg, transparent, rgba(46,125,50,0.4), transparent); margin: 1.5rem 0; }

    .raster-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 0.8rem; margin: 1rem 0; }
    .raster-thumb { background: #0a0a0a; border: 1px solid rgba(46,125,50,0.2); border-radius: 10px; padding: 0.5rem; text-align: center; transition: border-color 0.2s, transform 0.2s; }
    .raster-thumb:hover { border-color: rgba(76,175,80,0.5); transform: scale(1.02); }
    .raster-thumb img { border-radius: 6px; width: 100%; height: 90px; object-fit: cover; }
    .raster-thumb .thumb-label { font-size: 0.75rem; color: #a5d6a7; margin-top: 0.3rem; font-weight: 600; }
    .raster-thumb .thumb-ndvi { font-size: 0.7rem; color: #81c784; }

    .sidebar-section { background: rgba(13,30,13,0.5); border: 1px solid rgba(46,125,50,0.15); border-radius: 12px; padding: 1rem; margin-bottom: 1rem; }
    .sidebar-section h4 { color: #a5d6a7; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.5rem; }

    .stSidebar { background: linear-gradient(180deg, #050505, #0a0f0a, #050505) !important; border-right: 1px solid rgba(46,125,50,0.15) !important; }
    .stSelectbox label, .stSlider label, .stRadio label { color: #c8e6c9 !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 0px; background: #0a0a0a; border-radius: 10px; padding: 4px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; color: #a5d6a7 !important; }
    .stTabs [aria-selected="true"] { background: #1b5e20 !important; color: #fff !important; }
    .stDataFrame { background-color: #0d0d0d; border: 1px solid rgba(46,125,50,0.2); border-radius: 10px; }
    .stDownloadButton button { background: linear-gradient(135deg, #1b5e20, #2e7d32) !important; color: white !important; border: 1px solid rgba(76,175,80,0.3) !important; border-radius: 8px !important; font-weight: 600 !important; }
    .stDownloadButton button:hover { background: linear-gradient(135deg, #2e7d32, #388e3c) !important; }

    .footer-bar { text-align: center; color: #4a6a4a; padding: 1.5rem 0 1rem; font-size: 0.82rem; border-top: 1px solid rgba(46,125,50,0.1); margin-top: 2rem; }
    #MainMenu { visibility: hidden; } footer { visibility: hidden; } header { visibility: hidden; }
    </style>
""", unsafe_allow_html=True)

# ============================================
# DISTRICT DATA
# ============================================
DISTRICT_AREAS = {
    "Dhaka": 11875, "Faridpur": 2073, "Gazipur": 1800, "Gopalganj": 1490,
    "Kishoreganj": 2689, "Madaripur": 1145, "Manikganj": 1379, "Munshiganj": 955,
    "Narayanganj": 759, "Narsingdi": 1141, "Rajbari": 1119, "Shariatpur": 1181,
    "Tangail": 3414, "Bandarban": 4479, "Brahmanbaria": 1927, "Chandpur": 1704,
    "Chattogram": 5283, "Cumilla": 3085, "Cox's Bazar": 2492, "Feni": 928,
    "Khagrachhari": 2700, "Lakshmipur": 1456, "Noakhali": 3601, "Rangamati": 6116,
    "Bagerhat": 3959, "Chuadanga": 1174, "Jashore": 2606, "Jhenaidah": 1964,
    "Khulna": 4394, "Kushtia": 1601, "Magura": 1049, "Meherpur": 751,
    "Narail": 990, "Satkhira": 3858, "Bogura": 2920, "Chapai Nawabganj": 1703,
    "Joypurhat": 965, "Naogaon": 3436, "Natore": 1896, "Pabna": 2371,
    "Rajshahi": 2407, "Sirajganj": 2498, "Dinajpur": 3438, "Gaibandha": 2179,
    "Kurigram": 2245, "Lalmonirhat": 1247, "Nilphamari": 1547, "Panchagarh": 1405,
    "Rangpur": 2308, "Thakurgaon": 1781, "Jamalpur": 2032, "Mymensingh": 4363,
    "Netrokona": 2744, "Sherpur": 1364, "Habiganj": 2637, "Moulvibazar": 2599,
    "Sunamganj": 3670, "Sylhet": 3490, "Barguna": 1831, "Barishal": 2785,
    "Bhola": 3737, "Jhalokati": 749, "Patuakhali": 3221, "Pirojpur": 1308
}

DISTRICT_COORDINATES = {
    "Dhaka": (23.8103, 90.4125), "Chattogram": (22.3569, 91.7832), "Khulna": (22.8456, 89.5403),
    "Rajshahi": (24.3745, 88.6042), "Rangpur": (25.7439, 89.2752), "Mymensingh": (24.7471, 90.4203),
    "Sylhet": (24.8993, 91.8712), "Barishal": (22.7010, 90.3535), "Cumilla": (23.4683, 91.1747),
    "Tangail": (24.2511, 89.9163), "Bogura": (24.8462, 89.3693), "Dinajpur": (25.6272, 88.6331),
    "Jashore": (23.1634, 89.2182), "Narayanganj": (23.6238, 90.4999), "Gazipur": (24.0023, 90.4264),
    "Pabna": (24.0066, 89.2368), "Noakhali": (22.8696, 91.0994), "Cox's Bazar": (21.4272, 92.0057),
    "Bandarban": (22.1954, 92.2183), "Rangamati": (22.6333, 92.2000), "Sunamganj": (25.0655, 91.3950),
    "Habiganj": (24.3805, 91.4150), "Moulvibazar": (24.4829, 91.7701), "Kishoreganj": (24.4346, 90.7640),
    "Faridpur": (23.6048, 89.8421), "Gopalganj": (23.0101, 89.8215), "Madaripur": (23.1717, 90.2025),
    "Shariatpur": (23.2423, 90.3480), "Rajbari": (23.7548, 89.6384), "Manikganj": (23.8556, 90.0001),
    "Munshiganj": (23.5406, 90.5250), "Narsingdi": (23.9242, 90.7275), "Brahmanbaria": (23.9575, 91.1089),
    "Chandpur": (23.2322, 90.6716), "Feni": (23.0183, 91.4019), "Lakshmipur": (22.9420, 90.8322),
    "Khagrachhari": (23.1193, 91.9845), "Bagerhat": (22.6556, 89.7856), "Chuadanga": (23.6408, 88.8556),
    "Jhenaidah": (23.5440, 89.1685), "Kushtia": (23.9035, 89.1242), "Magura": (23.4855, 89.4170),
    "Meherpur": (23.7551, 88.6331), "Narail": (23.1675, 89.6315), "Satkhira": (22.7046, 89.0723),
    "Chapai Nawabganj": (24.5931, 88.2678), "Naogaon": (24.8087, 88.9461), "Natore": (24.4122, 88.9353),
    "Sirajganj": (24.4534, 89.7008), "Joypurhat": (25.0961, 89.0233), "Gaibandha": (25.3262, 89.5401),
    "Kurigram": (25.8077, 89.6390), "Lalmonirhat": (25.9026, 89.4448), "Nilphamari": (25.9137, 88.8509),
    "Panchagarh": (26.3333, 88.5500), "Thakurgaon": (26.0333, 88.4667), "Jamalpur": (24.9198, 89.9476),
    "Netrokona": (24.8806, 90.7352), "Sherpur": (25.0189, 90.0165), "Barguna": (22.1487, 90.1192),
    "Bhola": (22.6851, 90.6517), "Jhalokati": (22.6406, 90.2008), "Patuakhali": (22.3532, 90.3035),
    "Pirojpur": (22.5813, 90.0015)
}

DIVISIONS = {
    "Dhaka Division": ["Dhaka", "Faridpur", "Gazipur", "Gopalganj", "Kishoreganj", "Madaripur",
                       "Manikganj", "Munshiganj", "Narayanganj", "Narsingdi", "Rajbari", "Shariatpur", "Tangail"],
    "Chattogram Division": ["Bandarban", "Brahmanbaria", "Chandpur", "Chattogram", "Cumilla",
                            "Cox's Bazar", "Feni", "Khagrachhari", "Lakshmipur", "Noakhali", "Rangamati"],
    "Khulna Division": ["Bagerhat", "Chuadanga", "Jashore", "Jhenaidah", "Khulna", "Kushtia",
                        "Magura", "Meherpur", "Narail", "Satkhira"],
    "Rajshahi Division": ["Bogura", "Chapai Nawabganj", "Joypurhat", "Naogaon", "Natore",
                          "Pabna", "Rajshahi", "Sirajganj"],
    "Rangpur Division": ["Dinajpur", "Gaibandha", "Kurigram", "Lalmonirhat", "Nilphamari",
                         "Panchagarh", "Rangpur", "Thakurgaon"],
    "Mymensingh Division": ["Jamalpur", "Mymensingh", "Netrokona", "Sherpur"],
    "Sylhet Division": ["Habiganj", "Moulvibazar", "Sunamganj", "Sylhet"],
    "Barishal Division": ["Barguna", "Barishal", "Bhola", "Jhalokati", "Patuakhali", "Pirojpur"]
}

ECOSYSTEM_COEFFICIENTS = {
    'wetland': 14785, 'urban': 0, 'cropland': 92,
    'vegetation': 232, 'dense_vegetation': 969
}

# ============================================
# FUNCTIONS
# ============================================
def classify_land_cover(ndvi, mean_ndvi, std_ndvi):
    if ndvi < mean_ndvi - 2 * std_ndvi:
        return 'wetland', ECOSYSTEM_COEFFICIENTS['wetland']
    elif ndvi < mean_ndvi - std_ndvi:
        return 'urban', ECOSYSTEM_COEFFICIENTS['urban']
    elif ndvi < mean_ndvi:
        return 'cropland', ECOSYSTEM_COEFFICIENTS['cropland']
    elif ndvi < mean_ndvi + std_ndvi:
        return 'vegetation', ECOSYSTEM_COEFFICIENTS['vegetation']
    else:
        return 'dense_vegetation', ECOSYSTEM_COEFFICIENTS['dense_vegetation']

def calculate_par(doy=182, latitude=23.5, elevation=10, ea=1.5, kt=1.0):
    Gsc = 1367
    declination = 23.45 * math.sin(math.radians(360 / 365 * (doy - 81)))
    phi = math.radians(latitude)
    delta = math.radians(declination)
    cos_theta = math.sin(phi) * math.sin(delta) + math.cos(phi) * math.cos(delta)
    theta = math.acos(max(-1, min(1, cos_theta)))
    d2 = 1 / (1 + 0.033 * math.cos(2 * math.pi * doy / 365))
    P = 101.3 * ((293 - 0.0065 * elevation) / 293) ** 5.26
    W = 0.14 * ea * P + 2.1
    tau_sw = 0.35 + 0.627 * math.exp(
        -0.00146 * P / (kt * max(math.cos(theta), 0.01)) - 0.075 * (W / max(math.cos(theta), 0.01)) ** 0.4
    )
    Ks = (Gsc * max(cos_theta, 0) * tau_sw) / d2
    IPAR = 0.45 * Ks * 0.000001
    PAR = IPAR * 365 * 3600 * (4 / 52.3019031)
    return PAR

def calculate_npp(ndvi, par):
    FPAR = np.clip(-0.168 + 1.24 * ndvi, 0.1, 0.95)
    LUE = 1.8
    par_mj = par * 0.225
    npp = LUE * FPAR * par_mj
    return npp, FPAR

def load_exchange_rate_data():
    rates = {
        1990: 34.57, 1991: 36.60, 1992: 38.95, 1993: 39.57, 1994: 40.21,
        1995: 40.28, 1996: 41.79, 1997: 43.89, 1998: 46.91, 1999: 49.09,
        2000: 52.14, 2001: 55.81, 2002: 57.89, 2003: 58.15, 2004: 59.51,
        2005: 64.33, 2006: 68.93, 2007: 68.87, 2008: 68.60, 2009: 69.04,
        2010: 69.65, 2011: 74.15, 2012: 81.86, 2013: 78.10, 2014: 77.64,
        2015: 77.95, 2016: 78.47, 2017: 80.44, 2018: 83.47, 2019: 84.45,
        2020: 84.87, 2021: 85.08, 2022: 91.75, 2023: 106.31, 2024: 115.60,
        2025: 122.48, 2026: 122.48
    }
    base = 122.48
    for y in range(2027, 2041):
        base *= (1 + 0.0024)
        rates[y] = base
    return rates

def load_carbon_price_data():
    prices = {y: 20 for y in range(1990, 2025)}
    base = 20
    for y in range(2025, 2041):
        prices[y] = base * (1 + 0.05) ** (y - 2024)
    return prices

def calculate_carbon_sequestration(npp, area_ha, year, exchange_rates, carbon_prices):
    carbon_tons_per_ha = (npp / 1000) * 3.67
    total_carbon = carbon_tons_per_ha * area_ha
    er = exchange_rates.get(year, 122.48)
    cp = carbon_prices.get(year, 20)
    revenue_usd = total_carbon * cp
    revenue_bdt = revenue_usd * er
    return {'carbon_tons': total_carbon, 'revenue_crore': revenue_bdt / 10000000}

def calculate_ndvi_anomaly(current_ndvi, historical_ndvi_list):
    mean_ndvi = np.mean(historical_ndvi_list)
    std_ndvi = np.std(historical_ndvi_list)
    anomaly = current_ndvi - mean_ndvi
    z_score = anomaly / std_ndvi if std_ndvi > 0 else 0
    if z_score > 2: status = ">2 SD — Exceptionally high greenness"; message = "Exceptionally high greenness"
    elif z_score > 1: status = "1–2 SD — Above normal"; message = "Above-normal vegetation greenness"
    elif z_score > -1: status = "−1 to 1 SD — Normal"; message = "Normal vegetation condition"
    elif z_score > -2: status = "−2 to −1 SD — Moderate stress"; message = "Moderate stress or below-normal vegetation"
    else: status = "<−2 SD — Severe drought"; message = "Severe drought or vegetation stress"
    return {'mean_ndvi': mean_ndvi, 'std_ndvi': std_ndvi, 'anomaly': anomaly,
            'z_score': z_score, 'status': status, 'message': message}

def predict_future_ndvi(years, ndvi_values, target_years):
    X = np.array(years).reshape(-1, 1)
    y = np.array(ndvi_values)
    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X)
    model = LinearRegression()
    model.fit(X_poly, y)
    target_X = np.array(target_years).reshape(-1, 1)
    target_X_poly = poly.transform(target_X)
    predictions = model.predict(target_X_poly)
    predictions = np.clip(predictions, 0.1, 0.85)
    train_pred = model.predict(X_poly)
    r2 = r2_score(y, train_pred)
    return predictions, r2

def extract_year_from_filename(filename):
    match = re.search(r'(19|20)\d{2}', filename)
    return int(match.group()) if match else None

def read_raster_ndvi(file_bytes, filename):
    try:
        with rasterio.open(file_bytes) as src:
            data = src.read(1)
            nodata = src.nodata
            mask = (data != nodata) & (data >= 0) & (data <= 1) if nodata is not None else (data >= 0) & (data <= 1)
            valid = data[mask]
            if len(valid) == 0:
                return None, None, None, None
            return float(np.mean(valid)), float(np.std(valid)), float(np.min(valid)), float(np.max(valid))
    except Exception as e:
        st.error(f"Error reading {filename}: {e}")
        return None, None, None, None

def create_raster_preview(file_bytes, ndvi_mean):
    try:
        with rasterio.open(file_bytes) as src:
            data = src.read(1)
            nodata = src.nodata
            mask = (data != nodata) & (data >= 0) & (data <= 1) if nodata is not None else (data >= 0) & (data <= 1)
            display = np.where(mask, data, np.nan)
            fig, ax = plt.subplots(figsize=(2.2, 2.2), dpi=60)
            ax.imshow(display, cmap='YlGn', vmin=0, vmax=0.85)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_color('#1b5e20'); spine.set_linewidth(1.5)
            fig.patch.set_facecolor('#0a0a0a')
            plt.tight_layout(pad=0.2)
            buf = BytesIO()
            fig.savefig(buf, format='png', facecolor='#0a0a0a', bbox_inches='tight')
            plt.close(fig); buf.seek(0)
            return buf
    except:
        return None

# ============================================
# OPENSTREETMAP MAP (folium with OSM tiles)
# ============================================
def create_bangladesh_map(selected_district, ndvi_value=None, anomaly_status=None):
    m = folium.Map(
        location=[23.6850, 90.3563],
        zoom_start=7,
        tiles='OpenStreetMap'   # ← OpenStreetMap base map
    )
    # Add a dark overlay style via CartoDB Positron as secondary option
    folium.TileLayer(
        tiles='https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
        attr='CartoDB',
        name='Dark Mode',
        overlay=False,
        control=True
    ).add_to(m)
    folium.LayerControl().add_to(m)

    color = "red" if anomaly_status and "Severe" in anomaly_status else \
            "orange" if anomaly_status and "Moderate" in anomaly_status else \
            "blue" if anomaly_status and "Exceptional" in anomaly_status else "green"

    if selected_district in DISTRICT_COORDINATES:
        coords = DISTRICT_COORDINATES[selected_district]
        popup_html = f"""
        <div style="font-family:Arial,sans-serif;min-width:180px;">
            <b style="font-size:15px;color:#1b5e20;">📍 {selected_district}</b><br>
            <hr style="margin:4px 0;border-color:#ccc;">
            <span>Area: <b>{DISTRICT_AREAS.get(selected_district,'N/A'):,} km²</b></span><br>
            <span>Mean NDVI: <b>{ndvi_value:.4f if ndvi_value else 'N/A'}</b></span><br>
            <span>Status: <b>{anomaly_status if anomaly_status else 'Normal'}</b></span>
        </div>"""
        folium.Marker(
            coords, popup=folium.Popup(popup_html, max_width=240),
            tooltip=selected_district,
            icon=folium.Icon(color=color, icon='leaf', prefix='fa')
        ).add_to(m)
        folium.CircleMarker(
            coords, radius=18, color=color, fill=True,
            fill_color=color, fill_opacity=0.2, weight=2
        ).add_to(m)
    return m

# ============================================
# CHART FUNCTIONS
# ============================================
DARK_LAYOUT = dict(
    template='plotly_dark',
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(13,13,13,0.8)',
    font=dict(family='Calibri, Arial', color='#ccc'),
    legend=dict(font=dict(color='#aaa', family='Calibri, Arial')),
    xaxis=dict(gridcolor='rgba(255,255,255,0.06)', zerolinecolor='rgba(255,255,255,0.1)'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.06)', zerolinecolor='rgba(255,255,255,0.1)'),
    margin=dict(l=50, r=20, t=50, b=50)
)

def create_ndvi_chart(df, predictions, future_years, district):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['year'], y=df['ndvi'], mode='lines+markers', name='Historical NDVI',
        line=dict(color='#4CAF50', width=3),
        marker=dict(size=9, color='#4CAF50', line=dict(width=2, color='#1b5e20')),
        hovertemplate='<b>Year:</b> %{x}<br><b>NDVI:</b> %{y:.4f}<extra></extra>'
    ))
    if future_years:
        fig.add_trace(go.Scatter(
            x=future_years, y=predictions, mode='lines+markers', name='Predicted NDVI',
            line=dict(color='#FF9800', width=3, dash='dash'),
            marker=dict(size=9, color='#FF9800', symbol='diamond'),
            hovertemplate='<b>Year:</b> %{x}<br><b>Predicted:</b> %{y:.4f}<extra></extra>'
        ))
        # Confidence band
        upper = np.clip(np.array(predictions) + 0.03, 0, 1)
        lower = np.clip(np.array(predictions) - 0.03, 0, 1)
        fig.add_trace(go.Scatter(
            x=future_years + future_years[::-1],
            y=list(upper) + list(lower[::-1]),
            fill='toself', fillcolor='rgba(255,152,0,0.08)',
            line=dict(color='rgba(255,152,0,0)'), showlegend=False, name='Confidence'
        ))
    mean_v = np.mean(df['ndvi'])
    fig.add_hline(y=mean_v, line_dash="dot", line_color="rgba(150,150,150,0.5)",
                  annotation_text=f"Hist. Mean: {mean_v:.3f}", annotation_font_color="#888")
    layout = dict(**DARK_LAYOUT)
    layout['title'] = dict(text=f'📈 NDVI Trend — {district} District', font=dict(size=16, color='#e8f5e9'))
    layout['xaxis']['title'] = 'Year'
    layout['yaxis']['title'] = 'NDVI Value'
    layout['height'] = 420
    fig.update_layout(**layout)
    return fig

def create_carbon_chart(years, revenues, title):
    fig = go.Figure()
    med = np.median(revenues)
    colors = ['#4CAF50' if r >= med else '#2E7D32' for r in revenues]
    fig.add_trace(go.Bar(
        x=years, y=revenues, marker_color=colors,
        marker_line=dict(color='rgba(0,0,0,0.3)', width=1),
        hovertemplate='<b>Year:</b> %{x}<br><b>Revenue:</b> %{y:.2f} Cr Tk<extra></extra>'
    ))
    layout = dict(**DARK_LAYOUT)
    layout['title'] = dict(text=title, font=dict(size=15, color='#e8f5e9'))
    layout['xaxis']['title'] = 'Year'
    layout['yaxis']['title'] = 'Revenue (Crore BDT)'
    layout['height'] = 380
    fig.update_layout(**layout)
    return fig

def create_ecosystem_pie(carbon_rev, eco_val, climate_val):
    fig = go.Figure(data=[go.Pie(
        labels=['Carbon Credits', 'Land Cover Services', 'Climate Regulation'],
        values=[max(carbon_rev, 0.01), max(eco_val, 0.01), max(climate_val, 0.01)],
        marker=dict(colors=['#4CAF50', '#FF9800', '#2196F3'], line=dict(color='#000', width=2)),
        textinfo='label+percent',
        textfont=dict(color='#fff', family='Calibri, Arial', size=13),
        hole=0.42,
        hovertemplate='<b>%{label}</b><br>%{value:.1f} Cr Tk<br>%{percent}<extra></extra>'
    )])
    layout = dict(**DARK_LAYOUT)
    layout['height'] = 360
    layout['annotations'] = [dict(text='Services', x=0.5, y=0.5, font_size=14,
                                   font_color='#a5d6a7', showarrow=False)]
    fig.update_layout(**layout)
    return fig

def create_ndvi_distribution_chart(ndvi_values, years):
    mean_v = np.mean(ndvi_values)
    colors = ['#4CAF50' if v >= mean_v else '#2E7D32' for v in ndvi_values]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[str(y) for y in years], y=ndvi_values,
        marker_color=colors, marker_line=dict(color='rgba(0,0,0,0.3)', width=1),
        hovertemplate='<b>Year:</b> %{x}<br><b>NDVI:</b> %{y:.4f}<extra></extra>'
    ))
    fig.add_hline(y=mean_v, line_dash="dot", line_color="rgba(255,152,0,0.6)",
                  annotation_text=f"Mean: {mean_v:.4f}", annotation_font_color="#ff9800")
    layout = dict(**DARK_LAYOUT)
    layout['title'] = dict(text='📊 NDVI Distribution by Year', font=dict(size=15, color='#e8f5e9'))
    layout['xaxis']['title'] = 'Year'
    layout['yaxis']['title'] = 'Mean NDVI'
    layout['height'] = 360
    ymin = min(ndvi_values) - 0.05
    ymax = max(ndvi_values) + 0.05
    layout['yaxis']['range'] = [max(0, ymin), min(1, ymax)]
    fig.update_layout(**layout)
    return fig

def create_anomaly_gauge(z_score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(z_score, 2),
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Z-Score Anomaly", 'font': {'size': 16, 'color': '#e8f5e9', 'family': 'Calibri, Arial'}},
        delta={'reference': 0, 'increasing': {'color': '#4CAF50'}, 'decreasing': {'color': '#f44336'}},
        gauge={
            'axis': {'range': [-3, 3], 'tickcolor': '#aaa', 'tickfont': {'color': '#aaa'}},
            'bar': {'color': '#4CAF50' if z_score > 0 else '#f44336'},
            'bgcolor': '#111',
            'bordercolor': '#333',
            'steps': [
                {'range': [-3, -2], 'color': 'rgba(244,67,54,0.3)'},
                {'range': [-2, -1], 'color': 'rgba(255,152,0,0.2)'},
                {'range': [-1, 1], 'color': 'rgba(76,175,80,0.15)'},
                {'range': [1, 2], 'color': 'rgba(33,150,243,0.2)'},
                {'range': [2, 3], 'color': 'rgba(33,150,243,0.35)'},
            ],
            'threshold': {'line': {'color': '#fff', 'width': 2}, 'thickness': 0.75, 'value': z_score}
        }
    ))
    layout = dict(**DARK_LAYOUT)
    layout['height'] = 300
    fig.update_layout(**layout)
    return fig

# ============================================
# MAIN APP
# ============================================
def main():
    st.markdown("""
        <div class="hero-header">
            <h1>🌿 ECO-VISION: BANGLADESH</h1>
            <p class="subtitle">NDVI · NPP · Ecosystem Services · Future Predictions &nbsp;|&nbsp; 1990–2040</p>
            <p class="sub-subtitle">Satellite-based natural capital valuation for 64 districts — Raster-driven analysis</p>
        </div>
    """, unsafe_allow_html=True)

    exchange_rates = load_exchange_rate_data()
    carbon_prices = load_carbon_price_data()
    par_value = calculate_par()

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("""
            <div style="text-align:center; margin-bottom:1rem;">
                <div style="font-size:2.5rem;">🇧🇩</div>
                <div style="font-size:0.75rem; color:#4a6a4a; letter-spacing:2px; text-transform:uppercase;">ECO-VISION</div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="sidebar-section"><h4>🗺️ District Selection</h4>', unsafe_allow_html=True)
        division = st.selectbox("Division", list(DIVISIONS.keys()))
        district = st.selectbox("District", DIVISIONS[division])
        area_km2 = DISTRICT_AREAS.get(district, 1000)
        area_ha = area_km2 * 100
        st.markdown(f'<p style="font-size:0.82rem;color:#81c784;margin:0.4rem 0 0;">📐 {area_km2:,} km² · {area_ha:,} ha</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="sidebar-section"><h4>📂 Raster Upload</h4>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload NDVI Rasters (.tif)",
            type=['tif', 'tiff'],
            accept_multiple_files=True,
            help="Filename must contain a 4-digit year, e.g. ndvi_2015.tif"
        )
        st.markdown('</div>', unsafe_allow_html=True)

        selected_year = 2024
        predict_until = 2035

        if uploaded_files and len(uploaded_files) >= 5:
            st.markdown('<div class="sidebar-section"><h4>📅 Analysis Year</h4>', unsafe_allow_html=True)
            selected_year = st.slider("Year", 2000, 2040, 2024, 1)
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="sidebar-section"><h4>🔮 Prediction Horizon</h4>', unsafe_allow_html=True)
            predict_until = st.slider("Predict until", 2028, 2040, 2035)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("""
            <div style="margin-top:1rem;padding:0.8rem;background:rgba(13,46,13,0.4);border-radius:10px;
                        border:1px solid rgba(46,125,50,0.15);text-align:center;">
                <p style="font-size:0.78rem;color:#66bb6a;font-style:italic;margin:0;">
                    🌱 Protect vegetation = Protect income
                </p>
            </div>
        """, unsafe_allow_html=True)

    # ── No files ──
    if not uploaded_files:
        st.markdown("""
            <div class="info-box">
                <h4>🚀 Getting Started</h4>
                <ol style="line-height:2.2;">
                    <li>Select a <strong>Division</strong> and <strong>District</strong> from the sidebar</li>
                    <li>Upload at least <strong>5 NDVI raster files</strong> (.tif/.tiff)</li>
                    <li>Filename must contain a <strong>4-digit year</strong>:
                        <code style="background:#111;padding:2px 8px;border-radius:4px;color:#a5d6a7;">ndvi_2015.tif</code>
                        <code style="background:#111;padding:2px 8px;border-radius:4px;color:#a5d6a7;">Dhaka_2020.tif</code>
                    </li>
                    <li>The system auto-extracts the year and computes <strong>mean NDVI</strong></li>
                    <li>Use sliders to explore any year and predict the future</li>
                </ol>
            </div>
        """, unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
                <div style="padding:1.2rem;background:#0a0a0a;border:1px solid rgba(46,125,50,0.2);border-radius:12px;">
                    <h4 style="color:#a5d6a7;font-size:0.9rem;margin-bottom:0.8rem;">✅ Valid Filenames</h4>
                    <p style="color:#81c784;font-size:0.85rem;">ndvi_2010.tif</p>
                    <p style="color:#81c784;font-size:0.85rem;">Dhaka_NDVI_2015.tif</p>
                    <p style="color:#81c784;font-size:0.85rem;">2020_raster_ndvi.tiff</p>
                    <p style="color:#81c784;font-size:0.85rem;">district_2018_ndvi.tif</p>
                </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
                <div style="padding:1.2rem;background:#0a0a0a;border:1px solid rgba(244,67,54,0.2);border-radius:12px;">
                    <h4 style="color:#e57373;font-size:0.9rem;margin-bottom:0.8rem;">❌ Invalid Filenames</h4>
                    <p style="color:#ef9a9a;font-size:0.85rem;">raster_january.tif — no year</p>
                    <p style="color:#ef9a9a;font-size:0.85rem;">ndvi_data.tif — no year</p>
                    <p style="color:#ef9a9a;font-size:0.85rem;">my_raster.tiff — no year</p>
                    <p style="color:#ef9a9a;font-size:0.85rem;">ndvi15.tif — year not 4 digits</p>
                </div>
            """, unsafe_allow_html=True)
        return

    # ── Parse files ──
    parsed_data, skipped_files, seen_years = [], [], set()
    for f in uploaded_files:
        year = extract_year_from_filename(f.name)
        if year is None:
            skipped_files.append((f.name, "No year in filename")); continue
        if year in seen_years:
            skipped_files.append((f.name, f"Duplicate year {year}")); continue
        seen_years.add(year)
        file_bytes = BytesIO(f.read())
        mean_ndvi, std_ndvi, min_ndvi, max_ndvi = read_raster_ndvi(file_bytes, f.name)
        file_bytes.seek(0)
        if mean_ndvi is None:
            skipped_files.append((f.name, "No valid NDVI pixels")); continue
        preview_buf = create_raster_preview(file_bytes, mean_ndvi)
        parsed_data.append({'filename': f.name, 'year': year, 'mean_ndvi': mean_ndvi,
                            'std_ndvi': std_ndvi, 'min_ndvi': min_ndvi, 'max_ndvi': max_ndvi,
                            'preview': preview_buf})
    parsed_data.sort(key=lambda x: x['year'])

    if skipped_files:
        msgs = ''.join([f'<li><code style="color:#ffe0b2;">{n}</code> — {r}</li>' for n, r in skipped_files])
        st.markdown(f'<div class="warning-box"><h4>⚠️ Skipped Files</h4><ul>{msgs}</ul></div>', unsafe_allow_html=True)

    if len(parsed_data) < 5:
        st.markdown(f'<div class="error-box"><h4>❌ Insufficient Data</h4><p>Need at least 5 files. Got {len(parsed_data)}.</p></div>', unsafe_allow_html=True)
        return

    # ── Raster thumbnails ──
    st.markdown('<p class="section-header">🗂️ Uploaded Raster Files</p>', unsafe_allow_html=True)
    thumb_html = '<div class="raster-grid">'
    for item in parsed_data:
        thumb_html += '<div class="raster-thumb">'
        if item['preview']:
            b64 = base64.b64encode(item['preview'].read()).decode()
            thumb_html += f'<img src="data:image/png;base64,{b64}" alt="NDVI Preview">'
            item['preview'].seek(0)
        else:
            thumb_html += '<div style="height:90px;background:#111;border-radius:6px;display:flex;align-items:center;justify-content:center;color:#555;font-size:0.7rem;">No Preview</div>'
        thumb_html += f'<div class="thumb-label">📅 {item["year"]}</div>'
        thumb_html += f'<div class="thumb-ndvi">NDVI: {item["mean_ndvi"]:.4f}</div>'
        thumb_html += '</div>'
    thumb_html += '</div>'
    st.markdown(thumb_html, unsafe_allow_html=True)
    st.success(f"✅ {len(parsed_data)} raster files processed for **{district}**")

    # ── Build dataframe ──
    years_list = [d['year'] for d in parsed_data]
    ndvi_list = [d['mean_ndvi'] for d in parsed_data]
    df = pd.DataFrame({'year': years_list, 'ndvi': ndvi_list}).sort_values('year').reset_index(drop=True)
    mean_ndvi = np.mean(ndvi_list)
    std_ndvi = np.std(ndvi_list)

    # ── Selected year NDVI ──
    if selected_year in df['year'].values:
        current_ndvi = df[df['year'] == selected_year]['ndvi'].values[0]
    else:
        temp_pred, _ = predict_future_ndvi(years_list, ndvi_list, [selected_year])
        current_ndvi = temp_pred[0]

    future_years = list(range(max(years_list) + 1, predict_until + 1))
    predictions, r2 = predict_future_ndvi(years_list, ndvi_list, future_years)

    anomaly = calculate_ndvi_anomaly(current_ndvi, ndvi_list)
    land_cover, eco_coeff = classify_land_cover(current_ndvi, mean_ndvi, std_ndvi)
    npp, fpar = calculate_npp(current_ndvi, par_value)
    carbon = calculate_carbon_sequestration(npp, area_ha, selected_year, exchange_rates, carbon_prices)
    ecosystem_value = eco_coeff * area_ha / 10000000
    climate_value = ecosystem_value * 0.3
    total_value = carbon['revenue_crore'] + ecosystem_value + climate_value

    # ── Map ──
    m = create_bangladesh_map(district, current_ndvi, anomaly['status'])

    # ── KEY METRICS ──
    st.markdown('<p class="section-header">📊 Key Metrics</p>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f'<div class="metric-card"><h3>🌿 Current NDVI</h3><h2>{current_ndvi:.4f}</h2><p>{selected_year}</p><small>μ={mean_ndvi:.3f} σ={std_ndvi:.3f}</small></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><h3>💰 Total Value</h3><h2>{total_value:.1f}</h2><p>Crore BDT/yr</p><small>All ecosystem services</small></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><h3>🌲 Carbon Seq.</h3><h2>{carbon["carbon_tons"]/1000000:.2f}</h2><p>Mt CO₂e</p><small>${carbon_prices.get(selected_year,20):.1f}/ton</small></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><h3>🗺️ Land Cover</h3><h2 style="font-size:1.1rem;">{land_cover.replace("_"," ").title()}</h2><p>{eco_coeff:,} Tk/ha/yr</p><small>{ecosystem_value:.1f} Cr Tk</small></div>', unsafe_allow_html=True)
    with c5:
        st.markdown(f'<div class="metric-card"><h3>☀️ FPAR</h3><h2>{fpar:.3f}</h2><p>NPP: {npp:.1f} gC/m²/yr</p><small>Light absorption</small></div>', unsafe_allow_html=True)

    # ── Alerts ──
    if anomaly['z_score'] < -1:
        st.markdown(f'<div class="warning-box"><h4>⚠️ NDVI Anomaly — {district} ({selected_year})</h4><p>{anomaly["message"]}</p><p style="font-size:0.85rem;">Anomaly: {anomaly["anomaly"]:.4f} | Z-score: {anomaly["z_score"]:.2f} | Mean: {anomaly["mean_ndvi"]:.4f} | Std: {anomaly["std_ndvi"]:.4f}</p></div>', unsafe_allow_html=True)
    elif anomaly['z_score'] > 1.5:
        st.markdown(f'<div class="success-box"><h4>✨ Exceptional Greenness — {district} ({selected_year})</h4><p>{anomaly["message"]}</p><p style="font-size:0.85rem;">Z-score: {anomaly["z_score"]:.2f}</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="green-divider"></div>', unsafe_allow_html=True)

    # ── MAP + NDVI CHART ──
    col1, col2 = st.columns([1, 1.35])
    with col1:
        st.markdown('<p class="section-header">🗺️ District Map (OpenStreetMap)</p>', unsafe_allow_html=True)
        folium_static(m, width=430, height=400)
        st.caption(f"📍 {district} · {area_km2:,} km² · Analysis Year: {selected_year}")
    with col2:
        st.markdown('<p class="section-header">📈 NDVI Timeline & Prediction</p>', unsafe_allow_html=True)
        st.plotly_chart(create_ndvi_chart(df, predictions, future_years, district), use_container_width=True)
        st.caption(f"Polynomial R² = {r2:.4f} · {len(parsed_data)} observations")

    st.markdown('<div class="green-divider"></div>', unsafe_allow_html=True)

    # ── NDVI DIST + CARBON + GAUGE ──
    col1, col2, col3 = st.columns([1.2, 1.2, 0.9])
    with col1:
        st.markdown('<p class="section-header">📊 NDVI by Year</p>', unsafe_allow_html=True)
        st.plotly_chart(create_ndvi_distribution_chart(ndvi_list, years_list), use_container_width=True)
    with col2:
        st.markdown('<p class="section-header">💚 Carbon Revenue</p>', unsafe_allow_html=True)
        carbon_revs = []
        for _, row in df.iterrows():
            npp_h, _ = calculate_npp(row['ndvi'], par_value)
            c_h = calculate_carbon_sequestration(npp_h, area_ha, int(row['year']), exchange_rates, carbon_prices)
            carbon_revs.append(c_h['revenue_crore'])
        st.plotly_chart(create_carbon_chart(years_list, carbon_revs, f"Carbon Revenue — {district}"), use_container_width=True)
    with col3:
        st.markdown('<p class="section-header">🎯 Anomaly Gauge</p>', unsafe_allow_html=True)
        st.plotly_chart(create_anomaly_gauge(anomaly['z_score']), use_container_width=True)
        st.caption(anomaly['status'])

    st.markdown('<div class="green-divider"></div>', unsafe_allow_html=True)

    # ── PIE + STATS TABLE ──
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p class="section-header">🥧 Ecosystem Breakdown</p>', unsafe_allow_html=True)
        st.plotly_chart(create_ecosystem_pie(carbon['revenue_crore'], ecosystem_value, climate_value), use_container_width=True)
    with col2:
        st.markdown('<p class="section-header">📋 Raster Statistics</p>', unsafe_allow_html=True)
        stats_df = pd.DataFrame({
            'Year': [d['year'] for d in parsed_data],
            'File': [d['filename'] for d in parsed_data],
            'Mean NDVI': [f"{d['mean_ndvi']:.4f}" for d in parsed_data],
            'Std': [f"{d['std_ndvi']:.4f}" if d['std_ndvi'] else "N/A" for d in parsed_data],
            'Min': [f"{d['min_ndvi']:.4f}" if d['min_ndvi'] is not None else "N/A" for d in parsed_data],
            'Max': [f"{d['max_ndvi']:.4f}" if d['max_ndvi'] is not None else "N/A" for d in parsed_data]
        })
        st.dataframe(stats_df, use_container_width=True, hide_index=True, height=340)

    st.markdown('<div class="green-divider"></div>', unsafe_allow_html=True)

    # ── FUTURE TABLE ──
    st.markdown('<p class="section-header">🔮 Future Projections</p>', unsafe_allow_html=True)
    future_rows = []
    for i, (yr, pred) in enumerate(zip(future_years, predictions)):
        npp_f, _ = calculate_npp(pred, par_value)
        carb_f = calculate_carbon_sequestration(npp_f, area_ha, yr, exchange_rates, carbon_prices)
        lc_f, eco_f = classify_land_cover(pred, mean_ndvi, std_ndvi)
        eco_val_f = eco_f * area_ha / 10000000
        change = ((pred - predictions[i - 1]) / predictions[i - 1] * 100) if i > 0 else 0
        future_rows.append({
            'Year': yr, 'Predicted NDVI': f"{pred:.4f}",
            'Change (%)': f"{change:+.2f}%" if i > 0 else "—",
            'Land Cover': lc_f.replace('_', ' ').title(),
            'Carbon Rev (Cr Tk)': f"{carb_f['revenue_crore']:.1f}",
            'Eco Value (Cr Tk)': f"{eco_val_f:.1f}",
            'Total Value (Cr Tk)': f"{carb_f['revenue_crore'] + eco_val_f + eco_val_f * 0.3:.1f}"
        })
    future_df = pd.DataFrame(future_rows)
    st.dataframe(future_df, use_container_width=True, hide_index=True, height=max(300, len(future_rows) * 38 + 40))

    st.markdown('<div class="green-divider"></div>', unsafe_allow_html=True)

    # ── DOWNLOADS ──
    st.markdown('<p class="section-header">⬇️ Download Data</p>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.download_button("📥 NDVI Time Series", df.to_csv(index=False),
                           f"{district}_ndvi_timeseries.csv", "text/csv")
    with c2:
        st.download_button("📥 Raster Statistics", stats_df.to_csv(index=False),
                           f"{district}_raster_stats.csv", "text/csv")
    with c3:
        st.download_button("📥 Future Predictions", future_df.to_csv(index=False),
                           f"{district}_predictions.csv", "text/csv")
    with c4:
        complete = df.copy()
        complete['land_cover'] = [classify_land_cover(n, mean_ndvi, std_ndvi)[0] for n in df['ndvi']]
        complete['npp_gC_m2'] = [calculate_npp(n, par_value)[0] for n in df['ndvi']]
        st.download_button("📥 Complete Analysis", complete.to_csv(index=False),
                           f"{district}_complete.csv", "text/csv")

    st.markdown("""
        <div class="footer-bar">
            <p>🌿 <strong>ECO-VISION: BANGLADESH</strong> | Raster-driven NDVI & NPP Analysis</p>
            <p style="font-style:italic;margin-top:0.3rem;">"Protect vegetation = Protect income"</p>
            <p style="margin-top:0.3rem;font-size:0.75rem;color:#3a5a3a;">
                Landsat/Sentinel · Polynomial Regression · CASA Model · OpenStreetMap
            </p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
