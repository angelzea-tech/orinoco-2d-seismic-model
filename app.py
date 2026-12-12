import os
import struct
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Orinoco Heavy Oil Belt — 2D Seismic & AVO Model",
    page_icon="🛢️",
    layout="wide",
)

# ==========================================
# PURE-PYTHON SEG-Y & LAS LOADERS (NO SEGYIO)
# ==========================================
def ibm_to_ieee(ibm_uint32):
    """Convert 32-bit IBM floating-point SEG-Y samples to IEEE 754 float32."""
    sign = (ibm_uint32 >> 31) & 0x01
    exponent = (ibm_uint32 >> 24) & 0x7F
    fraction = ibm_uint32 & 0x00FFFFFF
    ieee = np.zeros(ibm_uint32.shape, dtype=np.float32)
    mask = fraction != 0
    ieee[mask] = (
        ((-1.0) ** sign[mask])
        * (fraction[mask].astype(np.float64) / (2**24))
        * (16.0 ** (exponent[mask].astype(np.float64) - 64))
    ).astype(np.float32)
    return ieee

@st.cache_data
def load_segy(filepath):
    """Pure-Python/NumPy SEG-Y Rev 1 reader (reads CDP_X from Bytes 181-184)."""
    with open(filepath, "rb") as f:
        raw = f.read()

    dt_us = struct.unpack(">H", raw[3216:3218])[0]
    ns = struct.unpack(">H", raw[3220:3222])[0]
    fmt = struct.unpack(">H", raw[3224:3226])[0]

    trace_bytes = 240 + ns * 4
    n_traces = (len(raw) - 3600) // trace_bytes

    data = np.zeros((ns, n_traces), dtype=np.float32)
    x_m = np.zeros(n_traces, dtype=np.float64)

    for i in range(n_traces):
        offset = 3600 + i * trace_bytes
        scalar = struct.unpack(">h", raw[offset + 70 : offset + 72])[0]
        cdp_x = struct.unpack(">i", raw[offset + 180 : offset + 184])[0]
        if scalar < 0:
            x_m[i] = cdp_x / abs(scalar)
        elif scalar > 0:
            x_m[i] = cdp_x * scalar
        else:
            x_m[i] = cdp_x

        trace_raw = raw[offset + 240 : offset + trace_bytes]
        if fmt == 1:
            ibm_vals = np.frombuffer(trace_raw, dtype=">u4")
            data[:, i] = ibm_to_ieee(ibm_vals)
        else:
            data[:, i] = np.frombuffer(trace_raw, dtype=">f4")

    dt_ms = dt_us / 1000.0
    twt_ms = np.arange(ns) * dt_ms
    return data, twt_ms, x_m

@st.cache_data
def load_las(filepath):
    """Parse LAS 2.0 ASCII section into a clean Pandas DataFrame."""
    curves = []
    in_curve = False
    data_lines = []
    with open(filepath, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("~"):
                in_curve = s.upper().startswith("~C")
                in_ascii = s.upper().startswith("~A")
                continue
            if in_curve:
                mnemonic = s.split(".")[0].strip()
                curves.append(mnemonic)
            elif "in_ascii" in locals() and in_ascii:
                data_lines.append([float(v) for v in s.split()])
    return pd.DataFrame(data_lines, columns=curves)

# ==========================================
# HEADER & SIDEBAR CONTROLS
# ==========================================
st.title("Orinoco Heavy Oil Belt — 2D Seismic, Rock Physics & AVO Model")
st.markdown(
    "Interactive **0 m to 1,250 m TD** forward model of the Miocene **Oficina Formation** (*Faja Petrolífera del Orinoco*): "
    "fluvial-estuarine channel belts, gravity-segregated **top-water over extra-heavy oil**, abandoned clay-plug barriers, "
    "lignite seams, and Guayana Shield basement."
)

datasets = {
    "Full-Stack Synthetic Seismic (42 Hz)": ("orinoco_0_to_TD_seismic.sgy", "RdBu_r", "Amplitude"),
    "AVO Gradient (B) — Fluid & Shear Contrast": ("orinoco_AVO_Gradient_B.sgy", "RdBu_r", "Gradient (B)"),
    "AVO Intercept (A) — Normal Reflectivity": ("orinoco_AVO_Intercept_A.sgy", "RdBu_r", "Intercept (A)"),
    "AVO Scale Poisson's Ratio (aA+bB)": ("orinoco_AVO_AplusB.sgy", "RdBu_r", "Scale Poisson Ratio (A+B)"),
    "Spectral Decomposition (10 Hz)": ("Orinoco_SpecDecon_10Hz.sgy", "Jet", "Spectral Decomposition (10 Hz)"),
    "Spectral Decomposition (22 Hz)": ("Orinoco_SpecDecon_22Hz.sgy", "Jet", "Spectral Decomposition (22 Hz)"),
    "Spectral Decomposition (70 Hz)": ("Orinoco_SpecDecon_70Hz.sgy", "Jet", "Spectral Decomposition (70 Hz)"),
    "LFM Velocity Model (Vp0, m/s)": ("orinoco_start_velocity.sgy", "Jet", "Vp0 (m/s)"),
    "LFM Shear Velocity (Vs0, m/s)": ("orinoco_start_vsvelocity.sgy", "Viridis_r", "Vs0 (m/s)"),
    "LFM Density Model (Rho0, g/cc)": ("orinoco_start_density.sgy", "Viridis", "Rho0 (g/cc)"),
    
}

st.sidebar.header("Display & Interpretation Controls")
choice = st.sidebar.selectbox("Select 2D Volume:", list(datasets.keys()))
gain = st.sidebar.slider("Color Clip Percentile:", 85, 100, 98)
zoom_reservoir = st.sidebar.checkbox("Zoom into Oficina Reservoir (520–850 ms)", value=False)
show_wells = st.sidebar.checkbox("Overlay Calibration Wells (Well-A & Well-B)", value=True)
show_hz_well = st.sidebar.checkbox("Show Proposed Horizontal Drainhole", value=True)

tab1, tab2, tab3 = st.tabs([
    "1. 2D Seismic, AVO & Velocity Viewer",
    "2. Calibration Well Logs (LAS 2.0)",
    "3. Model Equations & Download Center"
])

# ==========================================
# TAB 1: 2D SEISMIC / AVO / VELOCITY VIEWER
# ==========================================
with tab1:
    sgy_file, cmap, colorbar_label = datasets[choice]
    data, twt_ms, x_m = load_segy(sgy_file)

    if "Velocity" in choice or "Density" in choice:
        zmin, zmax = float(np.min(data)), float(np.max(data))
    else:
        vmax = float(np.percentile(np.abs(data), gain))
        zmin, zmax = -vmax, vmax

    fig = go.Figure(
        data=go.Heatmap(
            z=data,
            x=x_m,
            y=twt_ms,
            colorscale=cmap,
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(title=colorbar_label),
            hovertemplate="Distance X: %{x:.0f} m<br>TWT: %{y:.0f} ms<br>Value: %{z:.4f}<extra></extra>",
        )
    )

    if show_wells:
        fig.add_vline(
            x=1500, line_dash="dash", line_color="cyan", line_width=2,
            annotation_text="Well_A_Target (1500 m)", annotation_position="top left"
        )
        fig.add_vline(
            x=2600, line_dash="dash", line_color="lime", line_width=2,
            annotation_text="Well_B_ClayPlug (2600 m)", annotation_position="top right"
        )
    if show_hz_well:
        # Calibrate exact TVD & TWT directly from Well_A_Target.las
        df_well_a = load_las("Well_A_Target.las")
        # Locate the clean heavy-oil pay zone (SW < 0.25) inside the Upper Oficina channel (710-790 m)
        pay_zone = df_well_a[(df_well_a["DEPT"] >= 710) & (df_well_a["DEPT"] <= 790) & (df_well_a["SW"] < 0.25)]
        target_tvd_well_a = float(pay_zone["DEPT"].median())
        target_twt_well_a = float(pay_zone["TWT"].median())

        # Follow regional structural dip (~0.018 ms/m along X) from Heel (1200m) through Well-A (1500m) to Toe (2100m)
        x_traj = np.array([850.0, 1200.0, 1500.0, 2100.0])
        twt_heel = target_twt_well_a - 0.018 * (1500.0 - 1200.0)
        twt_toe  = target_twt_well_a + 0.018 * (2100.0 - 1500.0)
        twt_traj = np.array([twt_heel - 55.0, twt_heel, target_twt_well_a, twt_toe])

        fig.add_trace(
            go.Scatter(
                x=x_traj,
                y=twt_traj,
                mode="lines+markers",
                line=dict(color="gold", width=4),
                marker=dict(size=8, color="black", line=dict(color="gold", width=2)),
                name=f"Calibrated Horizontal Drainhole (Well-A Pay: {target_tvd_well_a:.1f} m / {target_twt_well_a:.1f} ms)",
            )
        )

   # if show_hz_well:
   #     fig.add_trace(
   #         go.Scatter(
   #            x=[850, 1200, 2100],
   #             y=[560, 622, 638],
   #             mode="lines+markers",
   #             line=dict(color="gold", width=4),
   #             marker=dict(size=7, color="black"),
   #             name="Proposed Horizontal Well (Lower Heavy-Oil Pay)",
   #         )
   #    )

    y_range = [850, 520] if zoom_reservoir else [float(twt_ms[-1]), 0.0]
    fig.update_yaxes(range=y_range, title="Two-Way Traveltime (ms)")
    fig.update_xaxes(title="Lateral Distance X (m)")
    fig.update_layout(height=620, margin=dict(l=20, r=20, t=40, b=20), legend=dict(orientation="h", y=1.06))
    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# TAB 2: CALIBRATION WELL LOGS (LAS 2.0)
# ==========================================
with tab2:
    well_choice = st.radio(
        "Select Calibration Well:",
        ["Well_A_Target.las (X = 1,500 m — Connected Heavy-Oil Fairway)",
         "Well_B_ClayPlug.las (X = 2,600 m — Abandoned Clay-Plug Barrier)"],
        horizontal=True,
    )
    las_file = "Well_A_Target.las" if "Well_A" in well_choice else "Well_B_ClayPlug.las"
    df_w = load_las(las_file)

    zoom_well = st.checkbox("Zoom into Oficina Channel Interval (620–860 m)", value=True)
    if zoom_well:
        df_plot = df_w[(df_w["DEPT"] >= 620) & (df_w["DEPT"] <= 860)]
    else:
        df_plot = df_w

    fig_w = make_subplots(
        rows=1, cols=4, shared_yaxes=True,
        subplot_titles=("Gamma Ray (API)", "Bulk Density (g/cc)", "Vp & Vs (m/s)", "Water Saturation Sw (v/v)"),
        horizontal_spacing=0.05
    )

    fig_w.add_trace(go.Scatter(x=df_plot["GR"], y=df_plot["DEPT"], line=dict(color="green", width=1.5), name="GR"), row=1, col=1)
    fig_w.add_trace(go.Scatter(x=df_plot["RHOB"], y=df_plot["DEPT"], line=dict(color="darkred", width=1.5), name="RHOB"), row=1, col=2)
    fig_w.add_trace(go.Scatter(x=df_plot["VP"], y=df_plot["DEPT"], line=dict(color="blue", width=1.5), name="Vp"), row=1, col=3)
    fig_w.add_trace(go.Scatter(x=df_plot["VS"], y=df_plot["DEPT"], line=dict(color="orange", width=1.5), name="Vs"), row=1, col=3)
    fig_w.add_trace(go.Scatter(x=df_plot["SW"], y=df_plot["DEPT"], line=dict(color="dodgerblue", width=2), name="Sw"), row=1, col=4)

    fig_w.update_yaxes(autorange="reversed", title="Measured Depth (m)", row=1, col=1)
    fig_w.update_xaxes(range=[0, 140], row=1, col=1)
    fig_w.update_xaxes(range=[1.3, 2.8], row=1, col=2)
    fig_w.update_xaxes(range=[0, 1.05], row=1, col=4)
    fig_w.update_layout(height=620, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_w, use_container_width=True)

# ==========================================
# TAB 3: MODEL EQUATIONS & DOWNLOAD CENTER
# ==========================================
with tab3:
    st.subheader("SEG-Y Rev 1 Header Map & Rock Physics Summary")
    st.markdown("""
    * **Grid Dimensions:** 500 traces (`X = 0` to `4,990 m`, step `10 m`), `Y = 1,000 m`, Depth `0` to `1,250 m TD`, TWT `0` to `1,150 ms` (`dt = 1 ms`).
    * **SEG-Y Coordinates:** Stored in direct unscaled meters (`Scalar = 1` at Bytes 71–72) at **`CDP_X` (Bytes 181–184)** and **`CDP_Y` (Bytes 185–188)**.
    * **Density Inversion Physics:** Extra-heavy oil (`~1.016 g/cc`, ~7.8° API) sits below fresh formation water (`~1.002 g/cc`), stiffening the sand frame (`Vp ≈ 2,720 m/s`, `Vs = 0.835 Vp - 0.820 km/s`).
    """)

    st.subheader("Download Raw SEG-Y & LAS 2.0 Files (OpendTect / Petrel Ready)")
    all_files = [
        "orinoco_0_to_TD_seismic.sgy",
        "orinoco_AVO_Intercept_A.sgy",
        "orinoco_AVO_Gradient_B.sgy",
        "orinoco_start_velocity.sgy",
        "orinoco_start_density.sgy",
        "orinoco_start_vsvelocity.sgy",
        "Well_A_Target.las",
        "Well_B_ClayPlug.las",
    ]
    cols = st.columns(4)
    for idx, fname in enumerate(all_files):
        if os.path.exists(fname):
            with cols[idx % 4]:
                with open(fname, "rb") as f:
                    st.download_button(f"⬇️ {fname}", f, file_name=fname, key=fname)

