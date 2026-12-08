from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="OVERHEAT | Predictive Maintenance AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    APP_DIR / "iot_sensor_telemetry_processed.csv",
    APP_DIR.parent / "iot_sensor_telemetry_processed.csv",
]


def resolve_data_file() -> Path:
    """Return the first existing dataset path, defaulting to the local folder path."""
    for candidate in DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    return DATA_CANDIDATES[0]


DATA_FILE = resolve_data_file()

# =========================================================
# 2. DESIGN TOKENS & THEME STYLING
# =========================================================

PALETTE: Dict[str, str] = {
    "bg_primary": "#070d1a",
    "bg_secondary": "#0f172a",
    "surface": "#132038",
    "surface_elevated": "#182947",
    "border": "#263c5e",
    "text_primary": "#f1f5f9",
    "text_secondary": "#cbd5e1",
    "text_muted": "#94a3b8",
    "cyan": "#22d3ee",
    "teal": "#14b8a6",
    "blue": "#38bdf8",
    "purple": "#a78bfa",
    "amber": "#fb923c",
    "rose": "#f87171",
    "emerald": "#34d399",
}

NAV_ITEMS: List[Tuple[str, str]] = [
    ("Executive Overview", "📊"),
    ("Sensor Monitoring", "📡"),
    ("Sensor Analytics", "📈"),
    ("Failure Analysis", "⚠️"),
    ("Model Performance", "🤖"),
    ("Dataset Explorer", "🗂️"),
    ("Project Information", "ℹ️"),
]

SENSOR_SPECS: Dict[str, Tuple[str, str, str]] = {
    "Temperature": ("Sensor_Temp_C", "Temperature (°C)", PALETTE["amber"]),
    "Vibration": ("Sensor_Vibration_mm", "Vibration (mm)", PALETTE["purple"]),
    "Voltage": ("Sensor_Voltage_V", "Voltage (V)", PALETTE["cyan"]),
    "Rolling Temperature Mean (12h)": (
        "Temp_Rolling_Mean_12h",
        "12h Rolling Temperature Mean (°C)",
        PALETTE["teal"],
    ),
    "Rolling Vibration Std (12h)": (
        "Vibration_Rolling_Std_12h",
        "12h Rolling Vibration Std (mm)",
        PALETTE["blue"],
    ),
}

MODEL_METRICS = {
    "test_records": 1993,
    "tn": 1990,
    "fp": 0,
    "fn": 3,
    "tp": 0,
    "accuracy": 99.85,
    "precision": 0.0,
    "recall": 0.0,
    "f1": 0.0,
}


def inject_custom_css() -> None:
    """Apply dark industrial analytics theme across Streamlit components."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Main App Background */
        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(34, 211, 238, 0.09) 0%, transparent 32%),
                radial-gradient(circle at 88% 12%, rgba(167, 139, 250, 0.08) 0%, transparent 34%),
                linear-gradient(155deg, #060b16 0%, #0b1324 52%, #0d172c 100%);
            color: #f1f5f9;
        }

        /* Keep top header unobtrusive */
        header[data-testid="stHeader"] {
            background: rgba(6, 11, 22, 0.72);
            backdrop-filter: blur(10px);
            border-bottom: 1px solid rgba(38, 60, 94, 0.45);
        }

        .block-container {
            max-width: 1480px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }

        /* Fixed Professional Left Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #091121 0%, #0d172c 100%);
            border-right: 1px solid #1f3354;
            min-width: 280px !important;
            max-width: 280px !important;
        }

        section[data-testid="stSidebar"] > div {
            padding-top: 1.1rem;
        }

        .sidebar-brand {
            background: linear-gradient(135deg, rgba(34, 211, 238, 0.14), rgba(167, 139, 250, 0.10));
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 14px;
        }

        .sidebar-brand-eyebrow {
            color: #22d3ee;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 2.2px;
            text-transform: uppercase;
        }

        .sidebar-brand-title {
            color: #f8fafc;
            font-size: 21px;
            font-weight: 800;
            margin-top: 4px;
            letter-spacing: 0.4px;
        }

        .sidebar-brand-sub {
            color: #94a3b8;
            font-size: 12px;
            margin-top: 2px;
        }

        .sidebar-section-title {
            color: #64748b;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 1.8px;
            text-transform: uppercase;
            margin: 12px 0 8px 4px;
        }

        /* Sidebar Radio Navigation */
        section[data-testid="stSidebar"] div[data-testid="stRadio"] > div {
            gap: 6px;
        }

        section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
            width: 100%;
            background: rgba(19, 32, 56, 0.55);
            border: 1px solid rgba(38, 60, 94, 0.75);
            border-radius: 11px;
            padding: 10px 14px;
            margin: 0;
            transition: all 0.18s ease;
            cursor: pointer;
        }

        section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {
            background: rgba(24, 41, 71, 0.95);
            border-color: #22d3ee;
            transform: translateX(2px);
        }

        section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) {
            background: linear-gradient(90deg, rgba(34, 211, 238, 0.22), rgba(20, 184, 166, 0.16));
            border: 1px solid #22d3ee;
            box-shadow: 0 0 18px rgba(34, 211, 238, 0.16);
        }

        section[data-testid="stSidebar"] div[data-testid="stRadio"] label p {
            color: #e2e8f0 !important;
            font-size: 13.5px;
            font-weight: 600;
        }

        section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p {
            color: #22d3ee !important;
            font-weight: 700;
        }

        .sidebar-status-box {
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid #1e3352;
            border-radius: 12px;
            padding: 12px 14px;
            margin-top: 14px;
            font-size: 12px;
            color: #cbd5e1;
        }

        .status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #14b8a6;
            box-shadow: 0 0 8px #14b8a6;
            margin-right: 7px;
        }

        /* Typography */
        h1, h2, h3, h4 {
            color: #f8fafc !important;
            font-weight: 700 !important;
        }

        p, label, span {
            color: #cbd5e1;
        }

        /* Hero & Section Headers */
        .page-hero {
            background: linear-gradient(120deg, rgba(19, 32, 56, 0.95), rgba(15, 23, 42, 0.92));
            border: 1px solid #28426b;
            border-left: 4px solid #22d3ee;
            border-radius: 18px;
            padding: 20px 24px;
            margin-bottom: 20px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
        }

        .page-eyebrow {
            color: #22d3ee;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 2.2px;
            text-transform: uppercase;
            margin-bottom: 4px;
        }

        .page-title {
            color: #f8fafc;
            font-size: 27px;
            font-weight: 800;
            line-height: 1.2;
            margin: 0;
        }

        .page-subtitle {
            color: #94a3b8;
            font-size: 14px;
            margin-top: 6px;
        }

        /* KPI Cards */
        .kpi-card {
            background: linear-gradient(145deg, #132038 0%, #0f1a2e 100%);
            border: 1px solid #263c5e;
            border-radius: 16px;
            padding: 18px 18px 16px 18px;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.22);
            height: 100%;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }

        .kpi-card:hover {
            border-color: #38bdf8;
            transform: translateY(-2px);
        }

        .kpi-label {
            color: #94a3b8;
            font-size: 11.5px;
            font-weight: 700;
            letter-spacing: 1.1px;
            text-transform: uppercase;
        }

        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 26px;
            font-weight: 700;
            margin-top: 8px;
            line-height: 1.15;
        }

        .kpi-sub {
            color: #94a3b8;
            font-size: 12px;
            margin-top: 6px;
        }

        /* Standard Streamlit Metric styling fallback */
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, #132038, #0f1a2e);
            border: 1px solid #263c5e;
            border-radius: 14px;
            padding: 16px;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.20);
        }

        [data-testid="stMetricLabel"] p {
            color: #94a3b8 !important;
            font-weight: 600 !important;
        }

        [data-testid="stMetricValue"] {
            color: #22d3ee !important;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700 !important;
        }

        /* Panel / Info Cards */
        .panel-card {
            background: linear-gradient(145deg, #121e34, #0d1628);
            border: 1px solid #243959;
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.20);
            height: 100%;
        }

        .panel-card h4 {
            color: #22d3ee !important;
            font-size: 12.5px;
            letter-spacing: 1.3px;
            text-transform: uppercase;
            margin: 0 0 8px 0;
        }

        .panel-card p {
            color: #cbd5e1;
            font-size: 13.5px;
            line-height: 1.55;
            margin: 0;
        }

        .workflow-step {
            background: rgba(19, 32, 56, 0.85);
            border: 1px solid #263c5e;
            border-top: 3px solid #14b8a6;
            border-radius: 14px;
            padding: 14px 15px;
            height: 100%;
        }

        .workflow-num {
            font-family: 'JetBrains Mono', monospace;
            color: #22d3ee;
            font-size: 12px;
            font-weight: 700;
        }

        .workflow-title {
            color: #f8fafc;
            font-size: 14px;
            font-weight: 700;
            margin: 4px 0 6px 0;
        }

        .workflow-desc {
            color: #94a3b8;
            font-size: 12.5px;
            line-height: 1.45;
        }

        /* Dark Input Widgets */
        .stSelectbox > div > div,
        .stMultiSelect > div > div,
        .stTextInput > div > div > input,
        .stDateInput > div > div > input {
            background-color: #132038 !important;
            color: #f1f5f9 !important;
            border-color: #263c5e !important;
            border-radius: 10px !important;
        }

        .stButton button, .stDownloadButton button {
            background: linear-gradient(90deg, #0891b2, #14b8a6);
            color: #ffffff;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.5rem 1.1rem;
        }

        .stButton button:hover, .stDownloadButton button:hover {
            background: linear-gradient(90deg, #06b6d4, #2dd4bf);
            color: #060b16;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid #263c5e;
            border-radius: 12px;
            overflow: hidden;
        }

        hr {
            border-color: rgba(38, 60, 94, 0.65);
            margin: 1.35rem 0;
        }

        .footer-bar {
            color: #64748b;
            text-align: center;
            font-size: 12px;
            padding: 20px 10px 8px 10px;
            border-top: 1px solid rgba(38, 60, 94, 0.5);
            margin-top: 28px;
        }

        /* Responsive adjustments */
        @media (max-width: 768px) {
            .page-title { font-size: 22px; }
            .kpi-value { font-size: 21px; }
            .block-container { padding-left: 1rem; padding-right: 1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 3. DATA LOADING & VALIDATION
# =========================================================

@st.cache_data(show_spinner="Loading sensor telemetry dataset...")
def load_data(file_path: str) -> pd.DataFrame:
    """Load, validate, and normalize the processed IoT telemetry CSV."""
    data = pd.read_csv(file_path)

    # Preserve compatibility with original column aliases
    aliases = {
        "Temp_Rolling_Mean_12h": ["Temp_Rolling_Mean_12h", "Temp_Rolling_Mean"],
        "Vibration_Rolling_Std_12h": [
            "Vibration_Rolling_Std_12h",
            "Vibration_Rolling_Std",
        ],
        "Failure_24h_Ahead": ["Failure_24h_Ahead", "Catastrophic_Failure"],
    }

    for standard_name, possible_names in aliases.items():
        if standard_name not in data.columns:
            for possible_name in possible_names:
                if possible_name in data.columns:
                    data = data.rename(columns={possible_name: standard_name})
                    break

    required_cols = [
        "Timestamp",
        "Sensor_Temp_C",
        "Sensor_Vibration_mm",
        "Sensor_Voltage_V",
        "Temp_Rolling_Mean_12h",
        "Vibration_Rolling_Std_12h",
        "Failure_24h_Ahead",
    ]

    missing = [col for col in required_cols if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce")
    for col in required_cols[1:]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    data["Failure_24h_Ahead"] = data["Failure_24h_Ahead"].fillna(0).astype(int)
    return data


# =========================================================
# 4. UI & PLOTLY HELPER FUNCTIONS
# =========================================================

def render_page_hero(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a consistent top banner for each dashboard page."""
    st.markdown(
        f"""
        <div class="page-hero">
            <div class="page-eyebrow">{eyebrow}</div>
            <div class="page-title">{title}</div>
            <div class="page-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    col,
    label: str,
    value: str,
    subtitle: str,
    accent: str = PALETTE["cyan"],
) -> None:
    """Render a styled KPI metric card inside a Streamlit column."""
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value" style="color: {accent};">{value}</div>
                <div class="kpi-sub">{subtitle}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def apply_chart_theme(
    fig: go.Figure,
    title: str = "",
    height: int = 420,
    x_title: str = "",
    y_title: str = "",
    show_legend: bool = True,
) -> go.Figure:
    """Apply high-contrast dark industrial Plotly styling with clean margins."""
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=title,
            font=dict(size=16, color="#f8fafc", family="Inter"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor="rgba(15, 23, 42, 0.72)",
        plot_bgcolor="rgba(10, 18, 34, 0.65)",
        font=dict(color="#e2e8f0", family="Inter", size=12),
        height=height,
        margin=dict(l=55, r=30, t=65, b=55),
        showlegend=show_legend,
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="#263c5e",
            borderwidth=1,
            font=dict(color="#e2e8f0", size=11.5),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        hoverlabel=dict(
            bgcolor="#0f172a",
            bordercolor="#22d3ee",
            font=dict(color="#f8fafc", size=12, family="Inter"),
        ),
    )
    fig.update_xaxes(
        title_text=x_title,
        title_font=dict(color="#cbd5e1", size=12.5),
        tickfont=dict(color="#94a3b8", size=11),
        gridcolor="rgba(148, 163, 184, 0.14)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        automargin=True,
    )
    fig.update_yaxes(
        title_text=y_title,
        title_font=dict(color="#cbd5e1", size=12.5),
        tickfont=dict(color="#94a3b8", size=11),
        gridcolor="rgba(148, 163, 184, 0.14)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        automargin=True,
    )
    return fig


def date_filter_widget(df: pd.DataFrame, key_prefix: str) -> pd.DataFrame:
    """Render a safe date-range picker and return the filtered dataframe."""
    min_date = df["Timestamp"].min().date()
    max_date = df["Timestamp"].max().date()
    date_range = st.date_input(
        "Date Range Filter",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key=f"{key_prefix}_date_range",
    )

    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_date, end_date = date_range
        if start_date > end_date:
            start_date, end_date = end_date, start_date
        mask = (df["Timestamp"].dt.date >= start_date) & (
            df["Timestamp"].dt.date <= end_date
        )
        return df.loc[mask].copy()
    return df.copy()


def build_event_window_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean sensor trajectories from -12h to +30h around failure warnings."""
    failure_indices = df.index[df["Failure_24h_Ahead"] == 1].tolist()
    offsets = list(range(-12, 31))
    records = []

    for offset in offsets:
        temps, vibs, volts = [], [], []
        for idx in failure_indices:
            target_idx = idx + offset
            if 0 <= target_idx < len(df):
                temps.append(df.at[target_idx, "Sensor_Temp_C"])
                vibs.append(df.at[target_idx, "Sensor_Vibration_mm"])
                volts.append(df.at[target_idx, "Sensor_Voltage_V"])
        if temps:
            records.append(
                {
                    "Hours_From_Warning": offset,
                    "Mean_Temp_C": sum(temps) / len(temps),
                    "Mean_Vibration_mm": sum(vibs) / len(vibs),
                    "Mean_Voltage_V": sum(volts) / len(volts),
                }
            )
    return pd.DataFrame(records)


# =========================================================
# 5. PAGE RENDERERS
# =========================================================

def render_executive_overview(df: pd.DataFrame) -> None:
    """Page 1: Executive Overview with KPIs, summary charts, workflow, and insights."""
    render_page_hero(
        "01 / EXECUTIVE OVERVIEW",
        "⚡ OVERHEAT — Industrial Predictive Maintenance Overview",
        "Consolidated operational telemetry summary, class balance diagnostics, and analytical pipeline.",
    )

    total_records = len(df)
    failure_count = int(df["Failure_24h_Ahead"].sum())
    normal_count = total_records - failure_count
    failure_pct = (failure_count / total_records * 100.0) if total_records else 0.0
    total_columns = df.shape[1]
    feature_count = len(
        [c for c in df.columns if c not in ("Timestamp", "Failure_24h_Ahead")]
    )
    start_ts = df["Timestamp"].min()
    end_ts = df["Timestamp"].max()
    duration_days = (end_ts - start_ts).days

    # 6 Required KPIs
    r1 = st.columns(3)
    render_kpi_card(
        r1[0],
        "Total Records",
        f"{total_records:,}",
        "Hourly processed telemetry rows",
        PALETTE["cyan"],
    )
    render_kpi_card(
        r1[1],
        "Normal Records",
        f"{normal_count:,}",
        "Target class 0 (No failure 24h ahead)",
        PALETTE["emerald"],
    )
    render_kpi_card(
        r1[2],
        "Failure Records",
        f"{failure_count:,}",
        "Target class 1 (Failure 24h ahead)",
        PALETTE["amber"],
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    r2 = st.columns(3)
    render_kpi_card(
        r2[0],
        "Failure Percentage",
        f"{failure_pct:.3f}%",
        f"1 positive per ~{max(1, normal_count // max(1, failure_count)):,} normal rows",
        PALETTE["rose"],
    )
    render_kpi_card(
        r2[1],
        "Total Features",
        f"{feature_count} ({total_columns} cols)",
        "3 raw sensors + 2 rolling features (+Timestamp & Target)",
        PALETTE["purple"],
    )
    render_kpi_card(
        r2[2],
        "Dataset Time Range",
        f"{start_ts.strftime('%Y-%m-%d')} → {end_ts.strftime('%Y-%m-%d')}",
        f"{duration_days:,} days span • Hourly cadence",
        PALETTE["blue"],
    )

    st.markdown("---")

    col_left, col_right = st.columns([1.0, 1.25])

    with col_left:
        st.subheader("Failure Distribution")
        donut_df = pd.DataFrame(
            {
                "Status": ["Normal (Class 0)", "Failure 24h Ahead (Class 1)"],
                "Records": [normal_count, failure_count],
            }
        )
        fig_donut = px.pie(
            donut_df,
            names="Status",
            values="Records",
            hole=0.64,
            color="Status",
            color_discrete_map={
                "Normal (Class 0)": PALETTE["teal"],
                "Failure 24h Ahead (Class 1)": PALETTE["amber"],
            },
        )
        fig_donut.update_traces(
            textposition="outside",
            textinfo="label+percent",
            textfont=dict(size=12, color="#f1f5f9"),
            marker=dict(line=dict(color="#0b1324", width=3)),
            hovertemplate="<b>%{label}</b><br>Records: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
        apply_chart_theme(
            fig_donut,
            title="Target Class Share (Failure_24h_Ahead)",
            height=390,
            show_legend=False,
        )
        fig_donut.add_annotation(
            text=f"<b>{total_records:,}</b><br><span style='font-size:11px;color:#94a3b8;'>Total Rows</span>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=18, color="#f8fafc"),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_right:
        st.subheader("Sensor Summary")
        sensor_cols = [
            "Sensor_Temp_C",
            "Sensor_Vibration_mm",
            "Sensor_Voltage_V",
            "Temp_Rolling_Mean_12h",
            "Vibration_Rolling_Std_12h",
        ]
        summary_df = (
            df[sensor_cols]
            .agg(["min", "mean", "std", "max"])
            .T.rename(
                columns={
                    "min": "Min",
                    "mean": "Average",
                    "std": "Std Dev",
                    "max": "Max",
                }
            )
        )
        summary_df.index = [
            "Temperature (°C)",
            "Vibration (mm)",
            "Voltage (V)",
            "Temp Rolling Mean 12h (°C)",
            "Vibration Rolling Std 12h (mm)",
        ]
        st.dataframe(summary_df.round(3), use_container_width=True, height=235)

        grouped_means = (
            df.groupby("Failure_24h_Ahead")[["Sensor_Temp_C", "Sensor_Vibration_mm"]]
            .mean()
            .reset_index()
        )
        grouped_means["Class"] = grouped_means["Failure_24h_Ahead"].map(
            {0: "Normal (0)", 1: "Failure 24h Ahead (1)"}
        )
        melted = grouped_means.melt(
            id_vars="Class",
            value_vars=["Sensor_Temp_C", "Sensor_Vibration_mm"],
            var_name="Sensor",
            value_name="Mean Value",
        )
        melted["Sensor"] = melted["Sensor"].map(
            {
                "Sensor_Temp_C": "Temperature (°C)",
                "Sensor_Vibration_mm": "Vibration (mm)",
            }
        )
        fig_cmp = px.bar(
            melted,
            x="Sensor",
            y="Mean Value",
            color="Class",
            barmode="group",
            text_auto=".2f",
            color_discrete_map={
                "Normal (0)": PALETTE["cyan"],
                "Failure 24h Ahead (1)": PALETTE["amber"],
            },
        )
        apply_chart_theme(
            fig_cmp,
            title="Mean Temperature & Vibration by Target Class",
            height=265,
            x_title="Sensor",
            y_title="Mean Reading",
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

    st.markdown("---")
    st.subheader("Project Workflow")

    steps = [
        (
            "STEP 01",
            "Telemetry Ingestion",
            "Hourly IoT readings for Temperature (°C), Vibration (mm), and Voltage (V) indexed by Timestamp.",
        ),
        (
            "STEP 02",
            "Feature Engineering",
            "12-hour rolling statistics: Temp_Rolling_Mean_12h and Vibration_Rolling_Std_12h capture thermal & mechanical drift.",
        ),
        (
            "STEP 03",
            "Target Labeling",
            "Failure_24h_Ahead = 1 flags rows exactly 24 hourly observations before a machine failure event.",
        ),
        (
            "STEP 04",
            "Chronological Split",
            "80:20 time-ordered split (7,972 train / 1,993 test) prevents future data leakage.",
        ),
        (
            "STEP 05",
            "Random Forest Eval",
            "100-tree balanced Random Forest evaluated via Confusion Matrix, Precision, Recall, and F1.",
        ),
    ]
    wf_cols = st.columns(5)
    for col, (num, title, desc) in zip(wf_cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="workflow-step">
                    <div class="workflow-num">{num}</div>
                    <div class="workflow-title">{title}</div>
                    <div class="workflow-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
    st.subheader("Important Dataset Insights")

    normal_temp = df.loc[df["Failure_24h_Ahead"] == 0, "Sensor_Temp_C"].mean()
    fail_temp = df.loc[df["Failure_24h_Ahead"] == 1, "Sensor_Temp_C"].mean()
    normal_vib = df.loc[df["Failure_24h_Ahead"] == 0, "Sensor_Vibration_mm"].mean()
    fail_vib = df.loc[df["Failure_24h_Ahead"] == 1, "Sensor_Vibration_mm"].mean()
    missing_total = int(df.isnull().sum().sum())

    i1, i2, i3 = st.columns(3)
    with i1:
        st.markdown(
            f"""
            <div class="panel-card">
                <h4>EXTREME CLASS IMBALANCE</h4>
                <p>
                Only <b>{failure_count}</b> out of <b>{total_records:,}</b> hourly records ({failure_pct:.3f}%)
                carry <code>Failure_24h_Ahead = 1</code>. Standard accuracy metrics are dominated by the
                <b>{normal_count:,}</b> normal observations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i2:
        st.markdown(
            f"""
            <div class="panel-card">
                <h4>PRE-FAILURE SENSOR ELEVATION</h4>
                <p>
                At 24h warning timestamps, mean temperature rises from <b>{normal_temp:.2f}°C</b> to
                <b>{fail_temp:.2f}°C</b> (+{fail_temp - normal_temp:.2f}°C), while mean vibration jumps
                from <b>{normal_vib:.2f} mm</b> to <b>{fail_vib:.2f} mm</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i3:
        st.markdown(
            f"""
            <div class="panel-card">
                <h4>DATA COMPLETENESS & CADENCE</h4>
                <p>
                The processed telemetry contains <b>{missing_total}</b> missing values across all
                <b>{total_columns}</b> columns, spanning <b>{duration_days:,}</b> days of continuous
                hourly records ready for temporal analysis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sensor_monitoring(df: pd.DataFrame) -> None:
    """Page 2: Sensor Monitoring with interactive time-series and summary stats."""
    render_page_hero(
        "02 / SENSOR MONITORING",
        "📡 Real-Time Style Historical Telemetry Monitoring",
        "Inspect individual raw and engineered rolling signals over custom date windows with failure-horizon markers.",
    )

    f1, f2, f3 = st.columns([1.4, 1.4, 1.0])
    with f1:
        selected_sensor = st.selectbox(
            "Select Sensor / Engineered Metric",
            list(SENSOR_SPECS.keys()),
            key="monitor_sensor_select",
        )
    with f2:
        filtered_df = date_filter_widget(df, "monitor")
    with f3:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        show_failures = st.checkbox(
            "Highlight Failure_24h_Ahead = 1",
            value=True,
            key="monitor_show_failures",
        )

    col_name, axis_label, line_color = SENSOR_SPECS[selected_sensor]

    if filtered_df.empty:
        st.warning("No telemetry records match the selected date range.")
        return

    s_min = float(filtered_df[col_name].min())
    s_max = float(filtered_df[col_name].max())
    s_avg = float(filtered_df[col_name].mean())
    s_std = float(filtered_df[col_name].std())

    k1, k2, k3, k4 = st.columns(4)
    render_kpi_card(k1, "Minimum", f"{s_min:.3f}", axis_label, PALETTE["cyan"])
    render_kpi_card(k2, "Maximum", f"{s_max:.3f}", axis_label, PALETTE["amber"])
    render_kpi_card(k3, "Average", f"{s_avg:.3f}", axis_label, PALETTE["teal"])
    render_kpi_card(k4, "Std Deviation", f"{s_std:.3f}", axis_label, PALETTE["purple"])

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    fig_ts = go.Figure()
    fig_ts.add_trace(
        go.Scatter(
            x=filtered_df["Timestamp"],
            y=filtered_df[col_name],
            mode="lines",
            name=selected_sensor,
            line=dict(color=line_color, width=2),
            hovertemplate=(
                "<b>Timestamp:</b> %{x|%Y-%m-%d %H:%M}<br>"
                f"<b>{axis_label}:</b> %{{y:.3f}}<extra></extra>"
            ),
        )
    )

    if show_failures:
        fail_pts = filtered_df[filtered_df["Failure_24h_Ahead"] == 1]
        if not fail_pts.empty:
            fig_ts.add_trace(
                go.Scatter(
                    x=fail_pts["Timestamp"],
                    y=fail_pts[col_name],
                    mode="markers",
                    name="Failure 24h Ahead (1)",
                    marker=dict(
                        color=PALETTE["rose"],
                        size=10,
                        symbol="diamond",
                        line=dict(color="#ffffff", width=1.5),
                    ),
                    hovertemplate=(
                        "<b>FAILURE 24H AHEAD</b><br>"
                        "<b>Timestamp:</b> %{x|%Y-%m-%d %H:%M}<br>"
                        f"<b>{axis_label}:</b> %{{y:.3f}}<extra></extra>"
                    ),
                )
            )

    apply_chart_theme(
        fig_ts,
        title=f"{selected_sensor} Time-Series Trajectory ({len(filtered_df):,} records)",
        height=450,
        x_title="Timestamp",
        y_title=axis_label,
    )
    fig_ts.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.06)
    st.plotly_chart(fig_ts, use_container_width=True)

    st.markdown("---")
    st.subheader("All Sensor Streams (Filtered Window)")

    tab_raw, tab_roll = st.tabs(
        ["Raw Sensors (Temp, Vibration, Voltage)", "Engineered Rolling Features (12h)"]
    )

    with tab_raw:
        c_a, c_b = st.columns(2)
        with c_a:
            fig_temp = px.line(
                filtered_df,
                x="Timestamp",
                y="Sensor_Temp_C",
                labels={"Sensor_Temp_C": "Temperature (°C)", "Timestamp": "Time"},
            )
            fig_temp.update_traces(line=dict(color=PALETTE["amber"], width=1.8))
            apply_chart_theme(
                fig_temp,
                title="Temperature Monitoring (Sensor_Temp_C)",
                height=330,
                x_title="Timestamp",
                y_title="Temperature (°C)",
                show_legend=False,
            )
            st.plotly_chart(fig_temp, use_container_width=True)

        with c_b:
            fig_vib = px.line(
                filtered_df,
                x="Timestamp",
                y="Sensor_Vibration_mm",
                labels={"Sensor_Vibration_mm": "Vibration (mm)", "Timestamp": "Time"},
            )
            fig_vib.update_traces(line=dict(color=PALETTE["purple"], width=1.8))
            apply_chart_theme(
                fig_vib,
                title="Vibration Monitoring (Sensor_Vibration_mm)",
                height=330,
                x_title="Timestamp",
                y_title="Vibration (mm)",
                show_legend=False,
            )
            st.plotly_chart(fig_vib, use_container_width=True)

        fig_volt = px.line(
            filtered_df,
            x="Timestamp",
            y="Sensor_Voltage_V",
            labels={"Sensor_Voltage_V": "Voltage (V)", "Timestamp": "Time"},
        )
        fig_volt.update_traces(line=dict(color=PALETTE["cyan"], width=1.8))
        apply_chart_theme(
            fig_volt,
            title="Voltage Monitoring (Sensor_Voltage_V)",
            height=320,
            x_title="Timestamp",
            y_title="Voltage (V)",
            show_legend=False,
        )
        st.plotly_chart(fig_volt, use_container_width=True)

    with tab_roll:
        r_a, r_b = st.columns(2)
        with r_a:
            fig_rmean = px.line(
                filtered_df,
                x="Timestamp",
                y="Temp_Rolling_Mean_12h",
                labels={
                    "Temp_Rolling_Mean_12h": "Rolling Temp Mean (°C)",
                    "Timestamp": "Time",
                },
            )
            fig_rmean.update_traces(line=dict(color=PALETTE["teal"], width=2.0))
            apply_chart_theme(
                fig_rmean,
                title="Rolling Temperature Mean (Temp_Rolling_Mean_12h)",
                height=350,
                x_title="Timestamp",
                y_title="Temp Rolling Mean (°C)",
                show_legend=False,
            )
            st.plotly_chart(fig_rmean, use_container_width=True)

        with r_b:
            fig_rstd = px.line(
                filtered_df,
                x="Timestamp",
                y="Vibration_Rolling_Std_12h",
                labels={
                    "Vibration_Rolling_Std_12h": "Rolling Vib Std (mm)",
                    "Timestamp": "Time",
                },
            )
            fig_rstd.update_traces(line=dict(color=PALETTE["blue"], width=2.0))
            apply_chart_theme(
                fig_rstd,
                title="Rolling Vibration Std Dev (Vibration_Rolling_Std_12h)",
                height=350,
                x_title="Timestamp",
                y_title="Vibration Rolling Std (mm)",
                show_legend=False,
            )
            st.plotly_chart(fig_rstd, use_container_width=True)


def render_sensor_analytics(df: pd.DataFrame) -> None:
    """Page 3: Cross-sensor scatter comparisons, correlations, and summary statistics."""
    render_page_hero(
        "03 / SENSOR ANALYTICS",
        "📈 Multi-Sensor Correlation & Relationship Analytics",
        "Analyze interactions across Temperature, Vibration, Voltage, and 12h rolling engineered features.",
    )

    c1, c2 = st.columns([1.4, 1.0])
    with c1:
        filtered_df = date_filter_widget(df, "analytics")
    with c2:
        target_filter = st.selectbox(
            "Target Class Filter",
            ["All Records", "Normal Only (0)", "Failure 24h Ahead Only (1)"],
            key="analytics_target_filter",
        )

    if target_filter == "Normal Only (0)":
        filtered_df = filtered_df[filtered_df["Failure_24h_Ahead"] == 0]
    elif target_filter == "Failure 24h Ahead Only (1)":
        filtered_df = filtered_df[filtered_df["Failure_24h_Ahead"] == 1]

    if filtered_df.empty:
        st.warning("No records match the current filters.")
        return

    plot_df = filtered_df.copy()
    plot_df["Target_Label"] = plot_df["Failure_24h_Ahead"].map(
        {0: "Normal (0)", 1: "Failure 24h Ahead (1)"}
    )
    color_map = {
        "Normal (0)": PALETTE["cyan"],
        "Failure 24h Ahead (1)": PALETTE["amber"],
    }

    st.subheader("Descriptive Statistics (Filtered Selection)")
    numeric_features = [
        "Sensor_Temp_C",
        "Sensor_Vibration_mm",
        "Sensor_Voltage_V",
        "Temp_Rolling_Mean_12h",
        "Vibration_Rolling_Std_12h",
    ]
    desc = (
        filtered_df[numeric_features]
        .agg(["count", "min", "mean", "std", "median", "max"])
        .T.rename(
            columns={
                "count": "Count",
                "min": "Min",
                "mean": "Average",
                "std": "Std Dev",
                "median": "Median",
                "max": "Max",
            }
        )
    )
    desc["Count"] = desc["Count"].astype(int)
    st.dataframe(desc.round(3), use_container_width=True)

    st.markdown("---")
    st.subheader("Pairwise Sensor Comparisons")

    # 1. Temperature vs Vibration Scatter Plot
    fig_tv = px.scatter(
        plot_df,
        x="Sensor_Temp_C",
        y="Sensor_Vibration_mm",
        color="Target_Label",
        color_discrete_map=color_map,
        opacity=0.68,
        hover_data=["Timestamp", "Sensor_Voltage_V"],
        labels={
            "Sensor_Temp_C": "Temperature (°C)",
            "Sensor_Vibration_mm": "Vibration (mm)",
            "Target_Label": "Target Status",
        },
    )
    fig_tv.update_traces(marker=dict(size=7, line=dict(width=0.4, color="#0b1324")))
    apply_chart_theme(
        fig_tv,
        title="Temperature vs Vibration Scatter Plot",
        height=440,
        x_title="Temperature (°C)",
        y_title="Vibration (mm)",
    )
    st.plotly_chart(fig_tv, use_container_width=True)

    col_left, col_right = st.columns(2)

    with col_left:
        # 2. Temperature vs Voltage comparison
        fig_tvolt = px.scatter(
            plot_df,
            x="Sensor_Temp_C",
            y="Sensor_Voltage_V",
            color="Target_Label",
            color_discrete_map=color_map,
            opacity=0.65,
            hover_data=["Timestamp", "Sensor_Vibration_mm"],
            labels={
                "Sensor_Temp_C": "Temperature (°C)",
                "Sensor_Voltage_V": "Voltage (V)",
                "Target_Label": "Target Status",
            },
        )
        fig_tvolt.update_traces(marker=dict(size=6))
        apply_chart_theme(
            fig_tvolt,
            title="Temperature vs Voltage Comparison",
            height=410,
            x_title="Temperature (°C)",
            y_title="Voltage (V)",
        )
        st.plotly_chart(fig_tvolt, use_container_width=True)

    with col_right:
        # 3. Vibration vs Voltage comparison
        fig_vvolt = px.scatter(
            plot_df,
            x="Sensor_Vibration_mm",
            y="Sensor_Voltage_V",
            color="Target_Label",
            color_discrete_map=color_map,
            opacity=0.65,
            hover_data=["Timestamp", "Sensor_Temp_C"],
            labels={
                "Sensor_Vibration_mm": "Vibration (mm)",
                "Sensor_Voltage_V": "Voltage (V)",
                "Target_Label": "Target Status",
            },
        )
        fig_vvolt.update_traces(marker=dict(size=6))
        apply_chart_theme(
            fig_vvolt,
            title="Vibration vs Voltage Comparison",
            height=410,
            x_title="Vibration (mm)",
            y_title="Voltage (V)",
        )
        st.plotly_chart(fig_vvolt, use_container_width=True)

    st.markdown("---")
    st.subheader("Feature Correlation Matrix")

    corr_cols = numeric_features + ["Failure_24h_Ahead"]
    corr_matrix = filtered_df[corr_cols].corr(numeric_only=True).round(3)
    short_labels = [
        "Temp (°C)",
        "Vibration (mm)",
        "Voltage (V)",
        "Temp Roll Mean",
        "Vib Roll Std",
        "Failure 24h",
    ]

    fig_corr = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=short_labels,
            y=short_labels,
            zmin=-1,
            zmax=1,
            text=corr_matrix.values,
            texttemplate="%{text:.2f}",
            textfont=dict(size=12, color="#ffffff"),
            colorscale=[
                [0.0, "#7c3aed"],
                [0.5, "#132038"],
                [1.0, "#22d3ee"],
            ],
            hovertemplate="<b>%{x} vs %{y}</b><br>Pearson r: %{z:.3f}<extra></extra>",
        )
    )
    apply_chart_theme(
        fig_corr,
        title="Pearson Correlation Heatmap Across Telemetry & Engineered Features",
        height=440,
        show_legend=False,
    )
    st.plotly_chart(fig_corr, use_container_width=True)


def render_failure_analysis(df: pd.DataFrame) -> None:
    """Page 4: Failure Analysis with class imbalance, target semantics, and failure patterns."""
    render_page_hero(
        "04 / FAILURE ANALYSIS",
        "⚠️ Failure Horizon & Class Imbalance Analysis",
        "Understanding the 24-hourly-rows-ahead target definition, failure progression patterns, and severe skew.",
    )

    total_records = len(df)
    failure_count = int(df["Failure_24h_Ahead"].sum())
    normal_count = total_records - failure_count
    failure_pct = (failure_count / total_records * 100.0) if total_records else 0.0
    imbalance_ratio = normal_count / failure_count if failure_count > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    render_kpi_card(
        k1,
        "Normal Records (0)",
        f"{normal_count:,}",
        f"{100.0 - failure_pct:.3f}% of dataset",
        PALETTE["cyan"],
    )
    render_kpi_card(
        k2,
        "Failure Records (1)",
        f"{failure_count:,}",
        "Exact 24 hourly rows ahead",
        PALETTE["amber"],
    )
    render_kpi_card(
        k3,
        "Failure Percentage",
        f"{failure_pct:.3f}%",
        "Severe rare-event rate",
        PALETTE["rose"],
    )
    render_kpi_card(
        k4,
        "Imbalance Ratio",
        f"{imbalance_ratio:,.1f} : 1",
        "Normal to Failure records",
        PALETTE["purple"],
    )

    st.markdown("---")

    col_a, col_b = st.columns([1.05, 1.25])

    with col_a:
        st.subheader("Normal vs Failure Distribution")
        dist_df = pd.DataFrame(
            {
                "Class": ["Normal (0)", "Failure 24h Ahead (1)"],
                "Count": [normal_count, failure_count],
                "Percentage": [100.0 - failure_pct, failure_pct],
            }
        )
        fig_bar = px.bar(
            dist_df,
            x="Class",
            y="Count",
            color="Class",
            text="Count",
            color_discrete_map={
                "Normal (0)": PALETTE["cyan"],
                "Failure 24h Ahead (1)": PALETTE["amber"],
            },
            hover_data={"Percentage": ":.3f"},
        )
        fig_bar.update_traces(
            textposition="outside",
            texttemplate="%{text:,}",
            textfont=dict(size=13, color="#f8fafc"),
            marker_line_width=0,
        )
        apply_chart_theme(
            fig_bar,
            title="Class Frequency Comparison",
            height=400,
            x_title="Target Class (Failure_24h_Ahead)",
            y_title="Number of Hourly Records",
            show_legend=False,
        )
        fig_bar.update_yaxes(range=[0, max(normal_count * 1.14, 10)])
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_b:
        st.subheader("Target Variable & Class Imbalance Explanation")
        st.markdown(
            f"""
            <div class="panel-card" style="margin-bottom: 14px;">
                <h4>TARGET DEFINITION: Failure_24h_Ahead</h4>
                <p>
                Each row represents one hourly telemetry snapshot. A value of
                <b style="color:#fb923c;">Failure_24h_Ahead = 1</b> means a machine failure event occurs
                <b>exactly 24 hourly rows ahead</b> of that timestamp—not within a broad 24-hour window,
                and not at the failure instant itself. All other observations are labeled
                <b style="color:#22d3ee;">0</b>.
                </p>
            </div>
            <div class="panel-card">
                <h4>WHY CLASS IMBALANCE MATTERS ({failure_count} / {total_records:,})</h4>
                <p>
                With <b>{normal_count:,}</b> normal rows against only <b>{failure_count}</b> positive
                rows (<b>{failure_pct:.3f}%</b>), a model can predict <code>0</code> for every row and
                still achieve <b>{100.0 - failure_pct:.2f}% accuracy</b>. Because standard tree impurity
                splits and point-in-time exact-row labels provide very few positive training examples,
                minority failure patterns are easily overwhelmed by normal operating variance.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Failure Pattern Visualizations")

    fail_rows = df[df["Failure_24h_Ahead"] == 1].copy()
    fig_timeline = go.Figure()
    fig_timeline.add_trace(
        go.Scatter(
            x=df["Timestamp"],
            y=df["Sensor_Temp_C"],
            mode="lines",
            name="Temperature (°C)",
            line=dict(color=PALETTE["cyan"], width=1.4),
            opacity=0.78,
            hovertemplate="<b>Time:</b> %{x|%Y-%m-%d %H:%M}<br><b>Temp:</b> %{y:.2f}°C<extra></extra>",
        )
    )
    fig_timeline.add_trace(
        go.Scatter(
            x=fail_rows["Timestamp"],
            y=fail_rows["Sensor_Temp_C"],
            mode="markers",
            name="Failure_24h_Ahead = 1",
            marker=dict(
                color=PALETTE["amber"],
                size=11,
                symbol="diamond",
                line=dict(color="#ffffff", width=1.5),
            ),
            hovertemplate=(
                "<b>24h Warning Point</b><br>"
                "<b>Time:</b> %{x|%Y-%m-%d %H:%M}<br>"
                "<b>Temp:</b> %{y:.2f}°C<extra></extra>"
            ),
        )
    )
    apply_chart_theme(
        fig_timeline,
        title="Temperature Timeline with All 24h-Ahead Failure Warning Markers",
        height=390,
        x_title="Timestamp",
        y_title="Temperature (°C)",
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

    p_left, p_right = st.columns(2)

    with p_left:
        profile_df = build_event_window_profile(df)
        fig_prof = go.Figure()
        fig_prof.add_trace(
            go.Scatter(
                x=profile_df["Hours_From_Warning"],
                y=profile_df["Mean_Temp_C"],
                mode="lines+markers",
                name="Mean Temp (°C)",
                line=dict(color=PALETTE["amber"], width=2.5),
                marker=dict(size=5),
                yaxis="y",
            )
        )
        fig_prof.add_trace(
            go.Scatter(
                x=profile_df["Hours_From_Warning"],
                y=profile_df["Mean_Vibration_mm"],
                mode="lines+markers",
                name="Mean Vibration (mm)",
                line=dict(color=PALETTE["purple"], width=2.5),
                marker=dict(size=5),
                yaxis="y2",
            )
        )
        fig_prof.add_vline(
            x=0,
            line_dash="dash",
            line_color=PALETTE["cyan"],
            annotation_text="t = 0h (Label=1)",
            annotation_position="top left",
            annotation_font=dict(color=PALETTE["cyan"], size=11),
        )
        fig_prof.add_vline(
            x=24,
            line_dash="dot",
            line_color=PALETTE["rose"],
            annotation_text="t = +24h (Failure)",
            annotation_position="top right",
            annotation_font=dict(color=PALETTE["rose"], size=11),
        )
        apply_chart_theme(
            fig_prof,
            title="Average Sensor Trajectory Around Failure Warnings (t=0 to +24h)",
            height=410,
            x_title="Hours Relative to Failure_24h_Ahead = 1",
            y_title="Mean Temperature (°C)",
        )
        fig_prof.update_layout(
            yaxis2=dict(
                title="Mean Vibration (mm)",
                title_font=dict(color=PALETTE["purple"], size=12),
                tickfont=dict(color=PALETTE["purple"], size=11),
                overlaying="y",
                side="right",
                showgrid=False,
            )
        )
        st.plotly_chart(fig_prof, use_container_width=True)

    with p_right:
        comp_df = df.copy()
        comp_df["Class"] = comp_df["Failure_24h_Ahead"].map(
            {0: "Normal (0)", 1: "Failure 24h Ahead (1)"}
        )
        fig_box = px.box(
            comp_df,
            x="Class",
            y="Sensor_Vibration_mm",
            color="Class",
            points="outliers",
            color_discrete_map={
                "Normal (0)": PALETTE["cyan"],
                "Failure 24h Ahead (1)": PALETTE["amber"],
            },
            labels={
                "Class": "Target Class",
                "Sensor_Vibration_mm": "Vibration (mm)",
            },
        )
        apply_chart_theme(
            fig_box,
            title="Vibration Distribution: Normal vs Failure_24h_Ahead = 1",
            height=410,
            x_title="Target Class",
            y_title="Vibration (mm)",
            show_legend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with st.expander("View All 15 Failure_24h_Ahead = 1 Telemetry Records"):
        st.dataframe(fail_rows.reset_index(drop=True), use_container_width=True)


def render_model_performance(df: pd.DataFrame) -> None:
    """Page 5: Honest Random Forest evaluation results, confusion matrix, and limitations."""
    render_page_hero(
        "05 / MODEL PERFORMANCE",
        "🤖 Random Forest Model Evaluation & Diagnostics",
        "Actual chronological 80:20 test-set results — highlighting the accuracy paradox under extreme class imbalance.",
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    render_kpi_card(
        k1,
        "Test Records",
        f"{MODEL_METRICS['test_records']:,}",
        "Chronological 20% split",
        PALETTE["cyan"],
    )
    render_kpi_card(
        k2,
        "Accuracy (Misleading)",
        f"{MODEL_METRICS['accuracy']:.2f}%",
        "1,990 / 1,993 matched",
        PALETTE["blue"],
    )
    render_kpi_card(
        k3,
        "Failure Precision",
        f"{MODEL_METRICS['precision']:.2f}",
        "0 TP / (0 TP + 0 FP)",
        PALETTE["amber"],
    )
    render_kpi_card(
        k4,
        "Failure Recall",
        f"{MODEL_METRICS['recall']:.2f}",
        "0 TP / (0 TP + 3 FN)",
        PALETTE["rose"],
    )
    render_kpi_card(
        k5,
        "Failure F1-Score",
        f"{MODEL_METRICS['f1']:.2f}",
        "Failed all 3 test failures",
        PALETTE["rose"],
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    st.error(
        "Critical Model Limitation: Although headline accuracy is 99.85%, the Random Forest model "
        "missed ALL 3 actual failure cases in the 1,993-record test set (True Positives = 0, "
        "False Negatives = 3, Failure Precision = 0, Failure Recall = 0, Failure F1-score = 0). "
        "This 99.85% accuracy is strictly an artifact of predicting the majority 'No Failure' class "
        "for every test observation and MUST NOT be interpreted as a successful failure detector."
    )

    st.markdown("---")

    col_cm, col_cmp = st.columns([1.15, 1.0])

    with col_cm:
        st.subheader("Confusion Matrix (Test Set: n = 1,993)")
        z_vals = [[MODEL_METRICS["tn"], MODEL_METRICS["fp"]], [MODEL_METRICS["fn"], MODEL_METRICS["tp"]]]
        text_labels = [
            [
                f"<b>TN = {MODEL_METRICS['tn']:,}</b><br>(99.85% of test)",
                f"<b>FP = {MODEL_METRICS['fp']}</b><br>(0.00% of test)",
            ],
            [
                f"<b>FN = {MODEL_METRICS['fn']}</b><br>(Missed all failures)",
                f"<b>TP = {MODEL_METRICS['tp']}</b><br>(0% failure recall)",
            ],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=["Predicted: No Failure (0)", "Predicted: Failure (1)"],
                y=["Actual: No Failure (0)", "Actual: Failure (1)"],
                text=text_labels,
                texttemplate="%{text}",
                textfont=dict(size=15, color="#ffffff"),
                colorscale=[
                    [0.0, "#172542"],
                    [0.25, "#1e3a5f"],
                    [0.65, "#0891b2"],
                    [1.0, "#22d3ee"],
                ],
                showscale=True,
                hovertemplate="<b>%{y}</b><br><b>%{x}</b><br>Count: %{z:,}<extra></extra>",
            )
        )
        apply_chart_theme(
            fig_cm,
            title="Confusion Matrix — Random Forest (Chronological 20% Test Split)",
            height=430,
            x_title="Predicted Label",
            y_title="Actual Label",
            show_legend=False,
        )
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_cmp:
        st.subheader("Actual vs Predicted Comparison")
        comp_df = pd.DataFrame(
            {
                "Class": [
                    "No Failure (0)",
                    "No Failure (0)",
                    "Failure 24h Ahead (1)",
                    "Failure 24h Ahead (1)",
                ],
                "Source": ["Actual Test Labels", "Model Predictions", "Actual Test Labels", "Model Predictions"],
                "Records": [1990, 1993, 3, 0],
            }
        )
        fig_avp = px.bar(
            comp_df,
            x="Class",
            y="Records",
            color="Source",
            barmode="group",
            text="Records",
            color_discrete_map={
                "Actual Test Labels": PALETTE["cyan"],
                "Model Predictions": PALETTE["purple"],
            },
        )
        fig_avp.update_traces(
            textposition="outside",
            texttemplate="%{text:,}",
            textfont=dict(color="#f8fafc", size=12),
        )
        apply_chart_theme(
            fig_avp,
            title="Test Set Class Counts: Actual vs Predicted (n = 1,993)",
            height=430,
            x_title="Target Class",
            y_title="Record Count",
        )
        fig_avp.update_yaxes(range=[0, 2300])
        st.plotly_chart(fig_avp, use_container_width=True)

    st.markdown("---")
    st.subheader("Chronological Test Window & Missed Failure Cases")

    if len(df) >= MODEL_METRICS["test_records"]:
        split_idx = len(df) - MODEL_METRICS["test_records"]
        test_df = df.iloc[split_idx:].copy()
        test_failures = test_df[test_df["Failure_24h_Ahead"] == 1]

        st.caption(
            f"Since TN = 1,990, FP = 0, FN = 3, and TP = 0 across the final {MODEL_METRICS['test_records']:,} "
            f"chronological rows ({test_df['Timestamp'].min()} → {test_df['Timestamp'].max()}), "
            "the model predicted class 0 for every test observation and missed the 3 actual failure warnings below."
        )

        fig_test = go.Figure()
        fig_test.add_trace(
            go.Scatter(
                x=test_df["Timestamp"],
                y=test_df["Sensor_Temp_C"],
                mode="lines",
                name="Test Set Temperature (°C)",
                line=dict(color=PALETTE["teal"], width=1.6),
            )
        )
        if not test_failures.empty:
            fig_test.add_trace(
                go.Scatter(
                    x=test_failures["Timestamp"],
                    y=test_failures["Sensor_Temp_C"],
                    mode="markers",
                    name="Missed Failure Warnings (FN = 3)",
                    marker=dict(
                        color=PALETTE["rose"],
                        size=12,
                        symbol="x",
                        line=dict(color="#ffffff", width=1.5),
                    ),
                    hovertemplate=(
                        "<b>FALSE NEGATIVE (Missed)</b><br>"
                        "<b>Time:</b> %{x|%Y-%m-%d %H:%M}<br>"
                        "<b>Actual:</b> 1 | <b>Predicted:</b> 0<br>"
                        "<b>Temp:</b> %{y:.2f}°C<extra></extra>"
                    ),
                )
            )
        apply_chart_theme(
            fig_test,
            title="Test Set Telemetry Window Highlighting the 3 Missed Failure Events (False Negatives)",
            height=360,
            x_title="Test Period Timestamp",
            y_title="Temperature (°C)",
        )
        st.plotly_chart(fig_test, use_container_width=True)

    st.markdown("---")
    m_left, m_right = st.columns([1.0, 1.2])

    with m_left:
        st.subheader("Model Configuration & Exact Metrics")
        eval_table = pd.DataFrame(
            {
                "Metric / Configuration": [
                    "Algorithm",
                    "Train-Test Split",
                    "Number of Estimators",
                    "Class Weight",
                    "Test Records",
                    "True Negatives (TN)",
                    "False Positives (FP)",
                    "False Negatives (FN)",
                    "True Positives (TP)",
                    "Accuracy",
                    "Failure Precision",
                    "Failure Recall",
                    "Failure F1-Score",
                ],
                "Reported Value": [
                    "Random Forest Classifier",
                    "Chronological 80:20",
                    "100",
                    "Balanced",
                    "1,993",
                    "1,990",
                    "0",
                    "3",
                    "0",
                    "99.85%",
                    "0",
                    "0",
                    "0",
                ],
            }
        )
        st.dataframe(eval_table, use_container_width=True, hide_index=True)

    with m_right:
        st.subheader("Why the Model Failed to Catch Failures")
        st.markdown(
            """
            <div class="panel-card" style="margin-bottom: 12px;">
                <h4>1. ACCURACY PARADOX</h4>
                <p>
                Predicting <code>0</code> for all 1,993 test rows yields <b>1,990 / 1,993 = 99.85%</b>
                accuracy. Accuracy alone cannot evaluate rare-event predictive maintenance models.
                </p>
            </div>
            <div class="panel-card" style="margin-bottom: 12px;">
                <h4>2. POINT-IN-TIME EXACT 24H LABELING</h4>
                <p>
                Only a single row exactly 24 hours before failure is labeled <code>1</code>, while
                neighboring hours (23h, 25h) with nearly identical sensor values are labeled <code>0</code>.
                This creates severe label overlap in feature space.
                </p>
            </div>
            <div class="panel-card">
                <h4>3. RECOMMENDED NEXT STEPS</h4>
                <p>
                • Replace exact 24h point labels with a <b>pre-failure hazard window</b> (e.g., 1–24h ahead).<br>
                • Tune decision thresholds using <b>PR-AUC</b> and <b>Recall@K</b> rather than default 0.50.<br>
                • Evaluate anomaly detection or gradient boosting with cost-sensitive loss.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_dataset_explorer(df: pd.DataFrame) -> None:
    """Page 6: Interactive Dataset Explorer with search, filters, dimensions, missing check, and CSV export."""
    render_page_hero(
        "06 / DATASET EXPLORER",
        "🗂️ Processed Telemetry Dataset Explorer",
        "Search, filter, inspect schema dimensions, audit missing values, and export processed records.",
    )

    f1, f2, f3 = st.columns([1.2, 1.0, 1.2])
    with f1:
        filtered_df = date_filter_widget(df, "explorer")
    with f2:
        target_opt = st.selectbox(
            "Filter by Failure_24h_Ahead",
            ["All (0 & 1)", "Normal (0)", "Failure 24h Ahead (1)"],
            key="explorer_target",
        )
    with f3:
        col_search = st.text_input(
            "Search Column Names",
            placeholder="e.g. Temp, Vibration, Rolling",
            key="explorer_col_search",
        )

    if target_opt == "Normal (0)":
        filtered_df = filtered_df[filtered_df["Failure_24h_Ahead"] == 0]
    elif target_opt == "Failure 24h Ahead (1)":
        filtered_df = filtered_df[filtered_df["Failure_24h_Ahead"] == 1]

    temp_min = float(df["Sensor_Temp_C"].min())
    temp_max = float(df["Sensor_Temp_C"].max())
    temp_range = st.slider(
        "Filter by Temperature Range (°C)",
        min_value=round(temp_min, 2),
        max_value=round(temp_max, 2),
        value=(round(temp_min, 2), round(temp_max, 2)),
        key="explorer_temp_slider",
    )
    filtered_df = filtered_df[
        (filtered_df["Sensor_Temp_C"] >= temp_range[0])
        & (filtered_df["Sensor_Temp_C"] <= temp_range[1])
    ]

    all_cols = list(df.columns)
    if col_search.strip():
        matched_cols = [c for c in all_cols if col_search.strip().lower() in c.lower()]
        default_cols = matched_cols if matched_cols else all_cols
        if not matched_cols:
            st.warning("No column names matched your search query; showing all columns.")
    else:
        default_cols = all_cols

    selected_cols = st.multiselect(
        "Select Columns to Display",
        options=all_cols,
        default=default_cols,
        key="explorer_col_select",
    )

    if not selected_cols:
        st.warning("Select at least one column to display the dataset table.")
        selected_cols = all_cols

    display_df = filtered_df[selected_cols]

    d1, d2, d3, d4 = st.columns(4)
    render_kpi_card(
        d1,
        "Filtered Rows",
        f"{display_df.shape[0]:,}",
        f"Out of {df.shape[0]:,} total rows",
        PALETTE["cyan"],
    )
    render_kpi_card(
        d2,
        "Displayed Columns",
        f"{display_df.shape[1]}",
        f"Out of {df.shape[1]} total columns",
        PALETTE["teal"],
    )
    render_kpi_card(
        d3,
        "Missing Values",
        f"{int(display_df.isnull().sum().sum()):,}",
        "Across selected columns",
        PALETTE["emerald"],
    )
    render_kpi_card(
        d4,
        "Dataset Memory",
        f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB",
        "In-memory DataFrame footprint",
        PALETTE["purple"],
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    st.dataframe(display_df, use_container_width=True, height=450)

    dl1, dl2 = st.columns([1, 1])
    with dl1:
        full_csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"⬇️ Download Complete Processed CSV ({len(df):,} rows)",
            data=full_csv,
            file_name="iot_sensor_telemetry_processed.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        filtered_csv = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"⬇️ Download Filtered View CSV ({len(display_df):,} rows)",
            data=filtered_csv,
            file_name="iot_sensor_telemetry_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("---")
    st.subheader("Missing Value & Data Type Analysis")

    audit_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(dt) for dt in df.dtypes],
            "Non-Null Count": [int(df[c].notnull().sum()) for c in df.columns],
            "Missing Count": [int(df[c].isnull().sum()) for c in df.columns],
            "Missing (%)": [round(float(df[c].isnull().mean() * 100), 3) for c in df.columns],
        }
    )
    st.dataframe(audit_df, use_container_width=True, hide_index=True)


def render_project_information(df: pd.DataFrame) -> None:
    """Page 7: Project Information, feature engineering details, and internship summary."""
    render_page_hero(
        "07 / PROJECT INFORMATION",
        "ℹ️ OVERHEAT — Predictive Maintenance AI Documentation",
        "Data Science Internship Project architecture, dataset schema, methodology, and engineering roadmap.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="panel-card">
                <h4>PROJECT OBJECTIVE</h4>
                <p>
                <b>OVERHEAT – Predictive Maintenance AI</b> investigates industrial IoT sensor telemetry
                (temperature, vibration, and voltage) to anticipate equipment overheating and mechanical
                degradation <b>24 hourly rows ahead</b> of failure, enabling proactive maintenance
                scheduling and reduced unplanned downtime.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="panel-card">
                <h4>TECHNOLOGY STACK</h4>
                <p>
                <b>Data Processing:</b> Python, Pandas, NumPy<br>
                <b>Machine Learning:</b> Scikit-learn (Random Forest Classifier)<br>
                <b>Dashboard & Visualization:</b> Streamlit, Plotly Express, Plotly Graph Objects<br>
                <b>Dataset Scope:</b> Historical processed telemetry (non-streaming)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
    st.subheader("Dataset Schema & Feature Engineering")

    schema_df = pd.DataFrame(
        {
            "Column Name": [
                "Timestamp",
                "Sensor_Temp_C",
                "Sensor_Vibration_mm",
                "Sensor_Voltage_V",
                "Temp_Rolling_Mean_12h",
                "Vibration_Rolling_Std_12h",
                "Failure_24h_Ahead",
            ],
            "Role": [
                "Time Index",
                "Raw Sensor",
                "Raw Sensor",
                "Raw Sensor",
                "Engineered Feature",
                "Engineered Feature",
                "Binary Target",
            ],
            "Description": [
                "Hourly observation timestamp from 2023-01-01 11:00 to 2024-02-20 15:00.",
                "Equipment operating temperature in degrees Celsius (°C).",
                "Mechanical vibration amplitude in millimeters (mm).",
                "Operating electrical supply voltage in Volts (V).",
                "12-hour rolling average of Sensor_Temp_C smoothing short-term thermal noise.",
                "12-hour rolling standard deviation of Sensor_Vibration_mm capturing instability.",
                "1 if failure occurs exactly 24 hourly rows ahead; 0 otherwise.",
            ],
        }
    )
    st.dataframe(schema_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Key Takeaways & Internship Roadmap")

    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(
            f"""
            <div class="panel-card">
                <h4>DATA REALITY</h4>
                <p>
                <b>{len(df):,}</b> hourly rows with <b>{int(df['Failure_24h_Ahead'].sum())}</b> positive
                24h-ahead warning labels and <b>{int(df.isnull().sum().sum())}</b> missing values.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            """
            <div class="panel-card">
                <h4>HONEST BENCHMARK</h4>
                <p>
                Baseline Random Forest achieved <b>99.85%</b> accuracy but <b>0.00</b> recall on the
                3 test failures—demonstrating why imbalance-aware metrics are mandatory.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r3:
        st.markdown(
            """
            <div class="panel-card">
                <h4>PRODUCTION IMPROVEMENTS</h4>
                <p>
                Next iteration: hazard-window labeling, threshold calibration via PR-AUC,
                SMOTE/cost-sensitive weighting, and drift monitoring.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# 6. MAIN APPLICATION ENTRY POINT
# =========================================================

def main() -> None:
    """Initialize UI, validate dataset, render sidebar navigation, and route active page."""
    inject_custom_css()

    if not DATA_FILE.exists():
        st.error("Processed dataset file not found: iot_sensor_telemetry_processed.csv")
        st.code(str(DATA_FILE))
        st.info(
            "Place `iot_sensor_telemetry_processed.csv` in the `OVERHEAT_Dashboard/` directory "
            "alongside `app.py` and refresh the application."
        )
        st.stop()

    try:
        df = load_data(str(DATA_FILE))
    except Exception as exc:
        st.error("Failed to load and validate `iot_sensor_telemetry_processed.csv`.")
        st.exception(exc)
        st.stop()

    # Fixed Left Sidebar Navigation
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-eyebrow">Industrial AI Suite</div>
                <div class="sidebar-brand-title">⚡ OVERHEAT</div>
                <div class="sidebar-brand-sub">Predictive Maintenance Analytics</div>
            </div>
            <div class="sidebar-section-title">Navigation Menu</div>
            """,
            unsafe_allow_html=True,
        )

        labels = [f"{icon}  {name}" for name, icon in NAV_ITEMS]
        selected_label = st.radio(
            "Navigation",
            labels,
            index=0,
            label_visibility="collapsed",
            key="sidebar_nav_radio",
        )
        selected_page = selected_label.split("  ", 1)[1]

        total_rows = len(df)
        total_fail = int(df["Failure_24h_Ahead"].sum())
        st.markdown(
            f"""
            <div class="sidebar-status-box">
                <div><span class="status-dot"></span><b>Dataset Loaded</b></div>
                <div style="margin-top:8px; color:#94a3b8;">
                    Records: <b style="color:#f1f5f9;">{total_rows:,}</b><br>
                    Failures (24h): <b style="color:#fb923c;">{total_fail}</b><br>
                    Span: <b style="color:#22d3ee;">{df['Timestamp'].min().strftime('%b %Y')} – {df['Timestamp'].max().strftime('%b %Y')}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Page Routing
    if selected_page == "Executive Overview":
        render_executive_overview(df)
    elif selected_page == "Sensor Monitoring":
        render_sensor_monitoring(df)
    elif selected_page == "Sensor Analytics":
        render_sensor_analytics(df)
    elif selected_page == "Failure Analysis":
        render_failure_analysis(df)
    elif selected_page == "Model Performance":
        render_model_performance(df)
    elif selected_page == "Dataset Explorer":
        render_dataset_explorer(df)
    elif selected_page == "Project Information":
        render_project_information(df)

   


if __name__ == "__main__":
    main()