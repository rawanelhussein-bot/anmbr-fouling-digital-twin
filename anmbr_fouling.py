import base64
import os
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTRO_VIDEO = os.path.join(BASE_DIR, "intro.mp4")
SPLASH_SECONDS = 3.5

# 1. إعدادات الصفحة
st.set_page_config(
    page_title="AnMBR Fouling Digital Twin",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 2. تنسيق CSS احترافي
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Cairo:wght@400;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Outfit', 'Cairo', sans-serif !important;
        }

        header[data-testid="stHeader"] {
            display: none !important;
            height: 0px !important;
        }

        [data-testid="stToolbar"] {
            display: none !important;
        }

        .stApp {
            background: linear-gradient(135deg, #0b132b 0%, #111d3a 55%, #1a2c56 100%) !important;
            color: #f1f5f9;
        }

        .main, [data-testid="stAppViewContainer"] {
            background: transparent !important;
        }

        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
        }

        .app-header {
            background: linear-gradient(90deg, #38bdf8 0%, #06b6d4 50%, #22c55e 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            font-size: 2.5rem !important;
            text-align: center;
            margin-bottom: 0.25rem;
            animation: pulseText 3s infinite alternate;
        }

        .app-subtitle {
            color: #94a3b8;
            text-align: center;
            font-size: 1.05rem;
            margin-bottom: 1.2rem;
            animation: fadeUp 0.6s ease-out;
        }

        @keyframes pulseText {
            0% {
                filter: drop-shadow(0 0 2px rgba(56, 189, 248, 0.25));
                letter-spacing: 0px;
            }
            100% {
                filter: drop-shadow(0 0 10px rgba(34, 197, 94, 0.55));
                letter-spacing: 0.6px;
            }
        }

        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes fillBar {
            from { width: 0%; }
            to { width: 100%; }
        }

        .splash-card {
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 22px;
            padding: 2rem;
            box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
            animation: fadeUp 0.6s ease-out;
        }

        .splash-bar {
            height: 6px;
            border-radius: 3px;
            background: rgba(148, 163, 184, 0.25);
            overflow: hidden;
            margin: 0.8rem 0;
        }

        .splash-bar > div {
            height: 100%;
            background: linear-gradient(90deg, #38bdf8, #22c55e);
            animation: fillBar 3s linear forwards;
        }

        .metric-card {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(56, 189, 248, 0.3);
            border-radius: 16px;
            padding: 1.2rem;
            text-align: center;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
            transition: transform 0.25s ease, border-color 0.25s ease;
            height: 100%;
        }

        .metric-card:hover {
            transform: translateY(-4px);
            border-color: #38bdf8;
        }

        .card-value {
            font-size: 2.1rem;
            font-weight: 800;
            color: #38bdf8;
            margin: 0.35rem 0;
        }

        .status-badge {
            border-radius: 12px;
            padding: 0.85rem 1rem;
            font-weight: 700;
            font-size: 1.05rem;
            text-align: center;
            margin: 0.6rem 0;
        }

        .status-normal {
            background: rgba(16, 185, 129, 0.22);
            border: 1px solid #10b981;
            color: #34d399;
        }

        .status-warning {
            background: rgba(245, 158, 11, 0.24);
            border: 1px solid #f59e0b;
            color: #fbbf24;
        }

        .status-critical {
            background: rgba(239, 68, 68, 0.24);
            border: 1px solid #ef4444;
            color: #f87171;
        }

        a {
            color: #38bdf8 !important;
            font-weight: 600;
        }

        .stButton > button, .stDownloadButton > button {
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.25), rgba(6, 182, 212, 0.2)) !important;
            border: 1.5px solid #38bdf8 !important;
            color: #f8fafc !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            padding: 0.55rem 1rem !important;
            transition: all 0.25s ease !important;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            background: #38bdf8 !important;
            color: #090f1e !important;
            box-shadow: 0 0 16px rgba(56, 189, 248, 0.45) !important;
        }

        [data-testid="stCheckbox"] label span {
            color: #f1f5f9 !important;
            font-weight: 600 !important;
        }

        [data-testid="stSlider"] label, [data-testid="stSlider"] div {
            color: #e2e8f0 !important;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid rgba(56, 189, 248, 0.3);
            border-radius: 12px;
            overflow: hidden;
            background: rgba(15, 23, 42, 0.85);
        }

        [data-testid="stVideo"] video, video {
            border-radius: 14px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


if st.session_state.get("present_mode", False):
    st.markdown(
        '''<style>
            html { font-size: 120% !important; }
            .card-value { font-size: 2.8rem !important; }
            .app-header { font-size: 3.2rem !important; }
            .status-badge { font-size: 1.4rem !important; }
        </style>''',
        unsafe_allow_html=True,
    )


# 3. الدوال الفيزيائية (قانون دارسي + اللزوجة)
def water_viscosity_pa_s(temp_c: float) -> float:
    return 2.414e-5 * (10.0 ** (247.8 / (temp_c + 273.15 - 140.0)))


def compute_r_total_1e12(
    tmp_kpa: np.ndarray | float, flux_lmh: np.ndarray | float, temp_c: float
):
    dp_pa = np.asarray(tmp_kpa) * 1000.0
    j_m_s = np.asarray(flux_lmh) / 3_600_000.0
    mu = water_viscosity_pa_s(temp_c)
    r_total = dp_pa / (mu * j_m_s)
    return r_total / 1e12


def compute_tmp_kpa(r_total_1e12: np.ndarray | float, flux_lmh: float, temp_c: float):
    r_total = np.asarray(r_total_1e12) * 1e12
    j_m_s = flux_lmh / 3_600_000.0
    mu = water_viscosity_pa_s(temp_c)
    return (mu * j_m_s * r_total) / 1000.0


# خصائص النموذج: R = TMP/(mu*J) فيها 1/J، فنمثلها صراحة بدل fit خطي مباشر على J
FEATURES = ["flux_lmh", "inv_flux", "mlss_over_j", "smp_over_j", "days_over_j"]


def build_features(flux, mlss, smp, days) -> pd.DataFrame:
    flux = np.atleast_1d(np.asarray(flux, dtype=float))
    mlss = np.atleast_1d(np.asarray(mlss, dtype=float))
    smp = np.atleast_1d(np.asarray(smp, dtype=float))
    days = np.atleast_1d(np.asarray(days, dtype=float))
    return pd.DataFrame(
        {
            "flux_lmh": flux,
            "inv_flux": 1.0 / flux,
            "mlss_over_j": mlss / flux,
            "smp_over_j": smp / flux,
            "days_over_j": days / flux,
        }
    )


# 4. تدريب النموذج
@st.cache_resource
def train_resistance_model(seed: int = 42):
    rng = np.random.default_rng(seed)
    n_samples = 300

    flux = rng.uniform(6.0, 32.0, size=n_samples)
    mlss = rng.uniform(5.0, 24.0, size=n_samples)
    smp = rng.uniform(15.0, 140.0, size=n_samples)
    days = rng.uniform(1.0, 120.0, size=n_samples)

    noise = rng.normal(0.0, 1.2, size=n_samples)
    tmp_kpa = 6.0 + 0.45 * flux + 0.35 * mlss + 0.08 * smp + 0.14 * days + noise
    r_target_1e12 = compute_r_total_1e12(tmp_kpa, flux, temp_c=25.0)

    df_raw = build_features(flux, mlss, smp, days)
    df_raw["r_total_1e12"] = r_target_1e12

    df_clean = df_raw.dropna().copy()
    q_low, q_high = df_clean["r_total_1e12"].quantile([0.01, 0.99])
    df_clean = df_clean[
        (df_clean["r_total_1e12"] >= q_low) & (df_clean["r_total_1e12"] <= q_high)
    ]

    model = LinearRegression()
    model.fit(df_clean[FEATURES], df_clean["r_total_1e12"])
    return model, df_clean


model, training_df = train_resistance_model()


def predict_r(flux, mlss, smp, days, mdl=None) -> np.ndarray:
    mdl = mdl or model
    pred = mdl.predict(build_features(flux, mlss, smp, days))
    return np.clip(pred, 0.0, None)


def fouling_rate_per_day(flux: float, mdl=None) -> float:
    """dR/dt (×10¹² m⁻¹ / day) عند معدل تدفق معيّن."""
    mdl = mdl or model
    return float(mdl.coef_[FEATURES.index("days_over_j")]) / float(flux)


def fit_from_measurements(df: pd.DataFrame):
    """Calibrate the model on real plant data (R computed with Darcy's law)."""
    need = ["flux_lmh", "mlss_g_l", "smp_mg_l", "operating_days", "tmp_kpa"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    d = df.copy()
    if "temp_c" not in d.columns:
        d["temp_c"] = 25.0
    d = d[need + ["temp_c"]].apply(pd.to_numeric, errors="coerce").dropna()
    d = d[(d["flux_lmh"] > 0) & (d["tmp_kpa"] > 0)]
    if len(d) < 10:
        raise ValueError("At least 10 valid rows are required.")
    mu = water_viscosity_pa_s(d["temp_c"].to_numpy())
    r = (d["tmp_kpa"].to_numpy() * 1000.0) / (mu * d["flux_lmh"].to_numpy() / 3_600_000.0) / 1e12
    feats = build_features(
        d["flux_lmh"], d["mlss_g_l"], d["smp_mg_l"], d["operating_days"]
    )
    m = LinearRegression().fit(feats[FEATURES], r)
    return m, float(m.score(feats[FEATURES], r)), len(d)


# 5. تهيئة الحالة
if "stage" not in st.session_state:
    st.session_state.stage = "splash"
if "splash_start" not in st.session_state:
    st.session_state.splash_start = time.time()

defaults = {
    "flux_lmh": 12.0,
    "mlss_g_l": 8.0,
    "smp_mg_l": 30.0,
    "temp_c": 25.0,
    "operating_days": 15,
    "forecast_horizon": 10,
    "r_limit_1e12": 12.0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def go_to_inputs():
    st.session_state.stage = "inputs"


def go_to_results():
    st.session_state.stage = "results"


def show_intro_video():
    """Intro video with music. Browsers block autoplay with sound until the
    user interacts, so it starts muted and unmutes on the first click/tap
    (or via the 'Sound on' button)."""
    if not os.path.exists(INTRO_VIDEO):
        return False
    with open(INTRO_VIDEO, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    components.html(
        f"""
        <div style="max-width:960px;margin:0 auto;font-family:sans-serif;">
          <video id="v" autoplay muted playsinline
                 style="width:100%;border-radius:14px;display:block;">
            <source src="data:video/mp4;base64,{b64}" type="video/mp4">
          </video>
          <div style="text-align:center;margin-top:8px;">
            <button id="snd" style="background:#0e2a47;color:#f8fafc;border:1.5px solid #38bdf8;
                    border-radius:10px;padding:6px 16px;font-weight:700;cursor:pointer;">
              🔊 Sound on</button>
          </div>
        </div>
        <script>
          const v = document.getElementById('v'), b = document.getElementById('snd');
          v.muted = false;
          v.play().catch(() => {{ v.muted = true; v.play(); }});
          b.onclick = () => {{ v.muted = false; v.currentTime = 0; v.play(); b.style.display='none'; }};
        </script>
        """,
        height=590,
    )
    return True


# =========================================================
# المرحلة 1: واجهة ترحيبية (فيديو 3 ثواني)
# =========================================================
if st.session_state.stage == "splash":
    st.markdown(
        '<div class="app-header">AnMBR Membrane Fouling Digital Twin</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="app-subtitle">Welcome • Initializing Resistance & Fouling Forecast Engine</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="splash-card">', unsafe_allow_html=True)
    show_intro_video()
    st.markdown('<div class="splash-bar"><div></div></div>', unsafe_allow_html=True)

    col_info, col_btn = st.columns([3, 1])
    with col_info:
        st.markdown("**Entering Data Input Stage automatically...**")
    with col_btn:
        st.button("Enter Now →", on_click=go_to_inputs, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # انتظار واحد فقط (بدون rerun متكرر) حتى لا يُعاد تشغيل الفيديو
    elapsed = time.time() - st.session_state.splash_start
    time.sleep(max(0.0, SPLASH_SECONDS - elapsed))
    st.session_state.stage = "inputs"
    st.rerun()


# =========================================================
# المرحلة 2: صفحة إدخال البيانات
# =========================================================
elif st.session_state.stage == "inputs":
    st.markdown(
        '<div class="app-header">Step 1 • Operating Parameters Input</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="app-subtitle">Set AnMBR process conditions, temperature, forecast horizon, and cleaning threshold</div>',
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown("### 🧪 Reactor & Filtration Inputs")
        st.session_state.flux_lmh = st.slider(
            "💧 Permeate Flux J (LMH)", 5.0, 35.0, st.session_state.flux_lmh, 0.5
        )
        st.session_state.mlss_g_l = st.slider(
            "🧬 MLSS Concentration (g/L)", 4.0, 25.0, st.session_state.mlss_g_l, 0.5
        )
        st.session_state.smp_mg_l = st.slider(
            "🦠 SMP Concentration (mg/L)", 10.0, 150.0, st.session_state.smp_mg_l, 1.0
        )
        st.session_state.temp_c = st.slider(
            "🌡️ Reactor Temperature (°C)", 15.0, 40.0, st.session_state.temp_c, 0.5
        )
        if st.session_state.flux_lmh > 12.0:
            st.warning(
                "Flux above 12 LMH is higher than the 5–12 LMH range commonly "
                "reported for AnMBRs [S1]."
            )
        if st.session_state.mlss_g_l > 12.0:
            st.warning(
                "MLSS above 12 g/L exceeds the 8–12 g/L range generally accepted "
                "for MBR practice [S3]."
            )
        st.caption(
            "Typical AnMBR flux: 5–12 LMH [S1] • practical MLSS: 8–12 g/L [S3]. "
            "References are listed at the bottom of the Results page."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown("### ⏱️ Forecast & Cleaning Threshold")
        st.session_state.operating_days = st.slider(
            "📅 Current Operating Day", 1, 90, st.session_state.operating_days, 1
        )
        st.session_state.forecast_horizon = st.slider(
            "🔭 Forecast Horizon (days)", 3, 30, st.session_state.forecast_horizon, 1
        )
        st.session_state.r_limit_1e12 = st.slider(
            "🚨 Cleaning Threshold R_limit (×10¹² m⁻¹)",
            4.0,
            30.0,
            st.session_state.r_limit_1e12,
            0.5,
        )

        mu_val = water_viscosity_pa_s(st.session_state.temp_c)
        st.info(f"Calculated Permeate Viscosity (μ): **{mu_val:.6f} Pa·s**")
        tmp_at_limit = float(
            compute_tmp_kpa(
                st.session_state.r_limit_1e12,
                st.session_state.flux_lmh,
                st.session_state.temp_c,
            )
        )
        st.caption(
            f"R_limit equals a TMP of ≈ {tmp_at_limit:.1f} kPa at the selected flux and "
            "temperature. A chemical clean was triggered at ≈ 35 kPa in a published "
            "MBR study [S4]."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    _, col_next, _ = st.columns([1, 2, 1])
    with col_next:
        st.button(
            "Run Digital Twin & View Results →",
            on_click=go_to_results,
            type="primary",
            use_container_width=True,
        )


# =========================================================
# المرحلة 3: صفحة النواتج والتحليلات
# =========================================================
else:
    flux_lmh = st.session_state.flux_lmh
    mlss_g_l = st.session_state.mlss_g_l
    smp_mg_l = st.session_state.smp_mg_l
    temp_c = st.session_state.temp_c
    operating_days = st.session_state.operating_days
    forecast_horizon = st.session_state.forecast_horizon
    r_limit_1e12 = st.session_state.r_limit_1e12

    st.markdown(
        '<div class="app-header">Step 2 • Fouling & Resistance Results</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="app-subtitle">Darcy-Law Resistance (R_total), Time-to-Cleaning Forecast, and Threshold Alert</div>',
        unsafe_allow_html=True,
    )

    col_back, col_re_splash, _ = st.columns([1.4, 1.4, 3])
    with col_back:
        st.button("← Edit Inputs", on_click=go_to_inputs, use_container_width=True)
    with col_re_splash:
        if st.button("🔄 Replay Welcome (3s)", use_container_width=True):
            st.session_state.splash_start = time.time()
            st.session_state.stage = "splash"
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    active_model = st.session_state.get("custom_model", model)
    using_custom = "custom_model" in st.session_state

    st.checkbox("🖥️ Presentation mode (larger text and chart fonts)", key="present_mode")
    if using_custom:
        st.success(
            f"Model calibrated on your uploaded measurements "
            f"(n = {st.session_state.custom_n}, R² = {st.session_state.custom_r2:.3f})."
        )
    else:
        st.info(
            "Demo model: trained on synthetic data for teaching purposes, not on plant "
            "measurements. Upload your own data in the calibration panel below for "
            "real predictions."
        )

    target_day = operating_days + forecast_horizon
    r_current = float(predict_r(flux_lmh, mlss_g_l, smp_mg_l, operating_days, active_model)[0])
    tmp_current = float(compute_tmp_kpa(r_current, flux_lmh, temp_c))
    r_forecast = float(predict_r(flux_lmh, mlss_g_l, smp_mg_l, target_day, active_model)[0])

    fouling_rate_a = fouling_rate_per_day(flux_lmh, active_model)
    if r_current >= r_limit_1e12:
        time_to_clean_str = "0.0 days (Clean Now)"
    elif fouling_rate_a > 0:
        days_left = (r_limit_1e12 - r_current) / fouling_rate_a
        time_to_clean_str = f"{days_left:.1f} days"
    else:
        time_to_clean_str = "Stable"

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div style="font-size:0.85rem; color:#94a3b8; font-weight:600;">Current R_total</div>
                <div class="card-value">{r_current:.2f} <span style="font-size:1rem;">×10¹² m⁻¹</span></div>
                <div style="font-size:0.82rem; color:#cbd5e1;">Equivalent TMP: <b>{tmp_current:.2f} kPa</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div style="font-size:0.85rem; color:#94a3b8; font-weight:600;">Forecast R_total (Day {target_day})</div>
                <div class="card-value">{r_forecast:.2f} <span style="font-size:1rem;">×10¹² m⁻¹</span></div>
                <div style="font-size:0.82rem; color:#cbd5e1;">Cleaning Limit: <b>{r_limit_1e12:.2f} ×10¹² m⁻¹</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div style="font-size:0.85rem; color:#94a3b8; font-weight:600;">Time to Threshold (t_clean)</div>
                <div class="card-value" style="font-size:1.7rem;">{time_to_clean_str}</div>
                <div style="font-size:0.82rem; color:#cbd5e1;">Fouling Rate: <b>{fouling_rate_a:.4f} ×10¹²/day</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        # الحالات الثلاث:
        #  Critical : R الحالية وصلت/تعدّت R_limit  -> نظّف الآن
        #  Warning  : R المتوقعة بنهاية الأفق >= 80% من R_limit -> خطّط للتنظيف
        #  Normal   : غير ذلك
        if r_current >= r_limit_1e12:
            badge_cls = "status-critical"
            state_title = "🚨 Cleaning Required"
            action_txt = "R_total reached R_limit. Clean now."
        elif r_forecast >= 0.80 * r_limit_1e12:
            badge_cls = "status-warning"
            state_title = "⚠️ Early Warning"
            if r_forecast >= r_limit_1e12:
                action_txt = "R_limit will be exceeded within the forecast horizon. Plan cleaning."
            else:
                action_txt = "Approaching 80% of R_limit. Plan cleaning."
        else:
            badge_cls = "status-normal"
            state_title = "✅ Normal Operation"
            action_txt = "R_total well below R_limit. Continue operation."

        st.markdown(
            f"""
            <div class="metric-card">
                <div style="font-size:0.85rem; color:#94a3b8; font-weight:600;">Operating State</div>
                <div class="status-badge {badge_cls}">{state_title}</div>
                <div style="font-size:0.82rem; color:#cbd5e1;">{action_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    present = st.session_state.get("present_mode", False)

    with st.expander("⚖️ Compare with Scenario B (what-if)"):
        use_b = st.checkbox("Show Scenario B on the chart", key="use_b")
        cb1, cb2, cb3 = st.columns(3)
        flux_b = cb1.slider("Scenario B – Flux (LMH)", 5.0, 35.0, 8.0, 0.5, key="flux_b")
        mlss_b = cb2.slider("Scenario B – MLSS (g/L)", 4.0, 25.0, float(mlss_g_l), 0.5, key="mlss_b")
        smp_b = cb3.slider("Scenario B – SMP (mg/L)", 10.0, 150.0, float(smp_mg_l), 1.0, key="smp_b")
        if use_b:
            rb_now = float(predict_r(flux_b, mlss_b, smp_b, operating_days, active_model)[0])
            rb_fc = float(predict_r(flux_b, mlss_b, smp_b, target_day, active_model)[0])
            rate_b = fouling_rate_per_day(flux_b, active_model)
            ttc_b = "0.0 (clean now)" if rb_now >= r_limit_1e12 else (
                f"{(r_limit_1e12 - rb_now) / rate_b:.1f}" if rate_b > 0 else "stable"
            )
            st.markdown(
                f"**Scenario A** (flux {flux_lmh:g} LMH): R now **{r_current:.2f}**, "
                f"day {target_day} **{r_forecast:.2f}**, time to limit **{time_to_clean_str}**  \n"
                f"**Scenario B** (flux {flux_b:g} LMH): R now **{rb_now:.2f}**, "
                f"day {target_day} **{rb_fc:.2f}**, time to limit **{ttc_b} days**"
            )

    st.subheader(
        "📈 Total Membrane Resistance (R_total) Forecast vs. Cleaning Threshold"
    )

    max_day = int(max(operating_days + forecast_horizon, 60))
    days_axis = np.arange(1, max_day + 1)

    sim_df = pd.DataFrame(
        {
            "flux_lmh": np.full(days_axis.shape, flux_lmh, dtype=float),
            "mlss_g_l": np.full(days_axis.shape, mlss_g_l, dtype=float),
            "smp_mg_l": np.full(days_axis.shape, smp_mg_l, dtype=float),
            "operating_days": days_axis.astype(float),
        }
    )
    R_COL = "Predicted R_total (×10¹² m⁻¹)"
    L_COL = "Cleaning Threshold R_limit (×10¹² m⁻¹)"
    sim_df[R_COL] = predict_r(
        sim_df["flux_lmh"], sim_df["mlss_g_l"], sim_df["smp_mg_l"], sim_df["operating_days"],
        active_model,
    )
    sim_df[L_COL] = r_limit_1e12

    # ---- مدى المحاور يُحسب تلقائياً من البيانات (لا يتغير مع الـ autorange) ----
    AXIS_TXT = "#e2e8f0"
    GRID = "rgba(148,163,184,0.28)"
    AXIS_LINE = "#94a3b8"

    r_b_series = None
    if use_b:
        r_b_series = predict_r(
            np.full(days_axis.shape, flux_b),
            np.full(days_axis.shape, mlss_b),
            np.full(days_axis.shape, smp_b),
            days_axis,
            active_model,
        )
    y_top = max(float(sim_df[R_COL].max()), float(r_limit_1e12))
    if r_b_series is not None:
        y_top = max(y_top, float(r_b_series.max()))
    y_max = y_top * 1.15
    # خطوة تقسيم "لطيفة" (1 / 2 / 5 × 10^n) بحيث تظهر ~8 تقسيمات
    raw_step = y_max / 8.0
    mag = 10 ** np.floor(np.log10(raw_step))
    y_dtick = float(next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw_step))
    y_max = float(np.ceil(y_max / y_dtick) * y_dtick)
    x_dtick = 5 if max_day <= 60 else 10 if max_day <= 120 else 20

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=sim_df["operating_days"],
            y=sim_df[R_COL],
            name="Scenario A – Predicted R_total" if use_b else "Predicted R_total",
            mode="lines",
            line=dict(color="#38bdf8", width=3.5),
            hovertemplate="R_total: <b>%{y:.2f}</b> ×10¹² m⁻¹<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sim_df["operating_days"],
            y=sim_df[L_COL],
            name="Cleaning Threshold R_limit",
            mode="lines",
            line=dict(color="#ef4444", width=2.5, dash="dash"),
            hovertemplate="R_limit: <b>%{y:.2f}</b> ×10¹² m⁻¹<extra></extra>",
        )
    )

    if r_b_series is not None:
        fig.add_trace(
            go.Scatter(
                x=days_axis,
                y=r_b_series,
                name="Scenario B – Predicted R_total",
                mode="lines",
                line=dict(color="#a78bfa", width=3, dash="dot"),
                hovertemplate="Scenario B: <b>%{y:.2f}</b> ×10¹² m⁻¹<extra></extra>",
            )
        )

    # نقطتا "الآن" و"نهاية الأفق"
    fig.add_trace(
        go.Scatter(
            x=[operating_days, target_day],
            y=[r_current, r_forecast],
            name="Current / Forecast",
            mode="markers+text",
            marker=dict(
                size=12,
                color=["#22c55e", "#f59e0b"],
                line=dict(color="#0b132b", width=2),
            ),
            text=["Now", f"Day {target_day}"],
            textposition="top center",
            textfont=dict(color=AXIS_TXT, size=13),
            hovertemplate="Day %{x}<br>R_total: <b>%{y:.2f}</b> ×10¹² m⁻¹<extra></extra>",
        )
    )

    axis_common = dict(
        showline=True,
        linecolor=AXIS_LINE,
        linewidth=2,
        mirror=True,
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        ticks="outside",
        tickwidth=2,
        tickcolor=AXIS_LINE,
        ticklen=6,
        tickfont=dict(color=AXIS_TXT, size=18 if present else 14),
        showspikes=True,
        spikecolor="#64748b",
        spikethickness=1,
        spikedash="dot",
        spikemode="across",
    )

    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="#111d3a",
        paper_bgcolor="#0b132b",
        font=dict(color=AXIS_TXT, size=18 if present else 14),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#152238", font_size=14, font_color="#f1f5f9"),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.12,
            yanchor="bottom",
            bgcolor="rgba(21,34,56,0.9)",
            bordercolor="#334155",
            borderwidth=1,
            font=dict(size=13, color=AXIS_TXT),
        ),
        margin=dict(l=80, r=30, t=70, b=70),
        height=640 if present else 520,
        xaxis=dict(
            title=dict(text="Operating Day", font=dict(size=21 if present else 16, color=AXIS_TXT)),
            range=[1, max_day],
            autorange=False,
            dtick=x_dtick,
            tick0=0,
            **axis_common,
        ),
        yaxis=dict(
            title=dict(
                text="Resistance (×10¹² m⁻¹)", font=dict(size=21 if present else 16, color=AXIS_TXT)
            ),
            range=[0, y_max],
            autorange=False,
            dtick=y_dtick,
            tick0=0,
            **axis_common,
        ),
    )

    plot_config = {
        "displaylogo": False,
        "displayModeBar": True,
        "scrollZoom": False,
        "responsive": True,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        "toImageButtonOptions": {
            "format": "png",
            "filename": "anmbr_R_total_forecast",
            "height": 720,
            "width": 1280,
            "scale": 2,
        },
    }

    # theme=None: يمنع Streamlit من تغيير ألوان/خطوط المحاور
    st.plotly_chart(fig, use_container_width=True, theme=None, config=plot_config)
    st.caption(
        "Hover over the chart to read exact values • use the 📷 camera icon (top-right of the chart) to download it as a PNG • double-click to reset the view."
    )

    if st.checkbox("📋 Show Processed Forecast & Simulation Data Table"):
        display_df = sim_df[
            [
                "operating_days",
                "flux_lmh",
                "mlss_g_l",
                "smp_mg_l",
                R_COL,
                L_COL,
            ]
        ].rename(columns={"operating_days": "Operating Day"})

        st.dataframe(display_df, use_container_width=True)

        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Forecast Data (CSV)",
            data=csv_bytes,
            file_name="anmbr_fouling_forecast.csv",
            mime="text/csv",
        )

    # ---------------- Cleaning frequency & cost ----------------
    with st.expander("🧮 Cleaning frequency & cost estimate"):
        rate_now = fouling_rate_per_day(flux_lmh, active_model)
        r_start = float(predict_r(flux_lmh, mlss_g_l, smp_mg_l, 1, active_model)[0])
        st.caption(
            "Assumes each chemical cleaning fully restores R_total to its day-1 value "
            "(optimistic) and that the fouling rate stays constant."
        )
        if rate_now > 0 and r_limit_1e12 > r_start:
            cycle_days = (r_limit_1e12 - r_start) / rate_now
            per_year = 365.0 / cycle_days
            cost_in = st.number_input(
                "Cost per cleaning event (enter your own value, currency of your choice)",
                min_value=0.0,
                value=0.0,
                step=50.0,
            )
            k1, k2, k3 = st.columns(3)
            k1.metric("Days between cleanings", f"{cycle_days:.0f}")
            k2.metric("Cleanings per year", f"{per_year:.1f}")
            k3.metric("Annual cleaning cost", f"{per_year * cost_in:,.0f}")
            st.caption(
                "For reference, a full-scale MBR study reported chemical cleaning every "
                "7–14 days under aggressive conditions [S5]."
            )
        else:
            st.write("R_limit is at or below the starting resistance, or fouling is not progressing.")

    # ---------------- Calibration with real data ----------------
    with st.expander("📂 Calibrate the model with your plant data (CSV)"):
        st.write(
            "Required columns: `flux_lmh, mlss_g_l, smp_mg_l, operating_days, tmp_kpa` "
            "(optional: `temp_c`). R_total is computed from TMP with Darcy's law "
            "(R = TMP / (μ·J)) [S2] and the model is refitted."
        )
        template = pd.DataFrame(
            {
                "flux_lmh": [10, 10, 10],
                "mlss_g_l": [9, 9, 9],
                "smp_mg_l": [30, 32, 35],
                "operating_days": [1, 2, 3],
                "tmp_kpa": [8.0, 8.4, 8.9],
                "temp_c": [25, 25, 25],
            }
        )
        st.download_button(
            "⬇️ Download CSV template (example values only)",
            template.to_csv(index=False).encode("utf-8"),
            file_name="anmbr_measurements_template.csv",
            mime="text/csv",
        )
        up = st.file_uploader("Upload measurements (CSV)", type=["csv"])
        if up is not None and st.button("Fit model to uploaded data"):
            try:
                m_new, r2_new, n_new = fit_from_measurements(pd.read_csv(up))
                st.session_state.custom_model = m_new
                st.session_state.custom_r2 = r2_new
                st.session_state.custom_n = n_new
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not fit the model: {exc}")
        if using_custom and st.button("Reset to demo model"):
            for k in ("custom_model", "custom_r2", "custom_n"):
                st.session_state.pop(k, None)
            st.rerun()

    # ---------------- Sources ----------------
    with st.expander("📚 Sources & assumptions"):
        st.markdown(
            """
**Equations**
- Total resistance: R_total = TMP / (J·μ) — Di Bella, Di Trapani & Judd, *Fouling mechanism elucidation in membrane bioreactors by bespoke physical cleaning*. [S2] https://core.ac.uk/download/188364938.pdf
- Water viscosity: μ = A·10^(B/(T−C)), A = 2.414×10⁻⁵ Pa·s, B = 247.8 K, C = 140 K (≈ 0.890 mPa·s at 25 °C). [S6] https://engineersedge.com/physics/water__density_viscosity_specific_weight_13146.htm

**Operating ranges and thresholds**
- [S1] Reported AnMBR flux is commonly 5–12 L/m²·h, versus 20–30 L/m²·h for full-scale aerobic MBRs — *Resource recovery from wastewater by anaerobic membrane bioreactors* (UTS). https://opus.lib.uts.edu.au/bitstream/10453/128694/4/Accepted%2BManuscript%2BResource%2Brecovery%2Bfrom%2Bwastewater%2Bby%2Banaerobic%2BMBRs%2B%28BITE%2B20417%29.pdf
- [S3] Biomass concentration in practical MBR applications is generally kept within 8–12 g TSS/L — Di Bella & Di Trapani, *A Brief Review on the Resistance-in-Series Model in MBRs*, Membranes (MDPI). https://pmc.ncbi.nlm.nih.gov/articles/PMC6409801
- [S4] In an MBR study on municipal wastewater, chemical cleaning was applied when TMP exceeded 35 kPa; total resistances of 3.73–6.13×10¹² m⁻¹ were reported (UTS, GemFloc™ study). https://opus.lib.uts.edu.au/bitstream/10453/141810/2/Accepted%20Manuscript%20Application%20of%20Gemfloc%20in%20MBR%20for%20real%20municipal%20wastewater%20treatment%20%28BITE%20123612%29.pdf
- [S5] Full-scale hollow-fibre MBR: TMP change over a cleaning cycle should not exceed 0.6 bar, with chemical cleaning every 7–14 days — *Water Research* (2012), doi:10.1016/j.watres.2012.05.004.
- [S7] Lab-scale AnMBR with stable flux of 4.3 LMH for 183 days at an average TMP of 0.25 bar — *Membranes* 2021, 11(6), 415. https://pmc.ncbi.nlm.nih.gov/articles/PMC8226899

**What is NOT from the literature**
- The demo model's coefficients (how R depends on flux, MLSS, SMP and time) come from a synthetic dataset created for teaching. Treat its numbers as illustrative, and calibrate with real measurements before drawing conclusions.
- The default R_limit (12 ×10¹² m⁻¹) corresponds to ≈ 35 kPa at 12 LMH and 25 °C, chosen to match [S4]; set your own limit for your plant.
- Cost values are entered by the user; none are assumed.
            """
        )
        
        
        
        
        
        
    st.divider()
st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap" rel="stylesheet">
    <div style="
        font-family: 'Poppins', sans-serif;
        background: rgba(255, 255, 255, 0.03);
        border-left: 3px solid #f59e0b;
        border-radius: 6px;
        padding: 10px 14px;
        margin-top: 8px;
        font-size: 0.9rem;
        line-height: 1.65;
        color: #e2e8f0;
    ">
        <div style="color: #fbbf24; font-weight: 700; font-size: 0.96rem;">
            Rawan Elhussein Ahmed Awad
        </div>
        <div style="color: #fde68a; font-weight: 500; font-size: 0.88rem;">
            Chemical Engineering
        </div>
        <div>Contact: <span style="color: #38bdf8;">Rawanelhusseinnew@gmail.com</span></div>
        <div style="color: #cbd5e1; font-size: 0.84rem;">
            © 2026 Rawan Elhussein. All rights reserved.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)