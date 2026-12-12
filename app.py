import os
import struct
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
#import streamlit as st
#import numpy as np
#import plotly.graph_objects as go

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
# ==========================================
# TAB 4: AVO MODELLING
# ==========================================
with tab4:
    # ==========================================
# STREAMLIT SESSION STATE INITIALIZATION
# ==========================================

if "reference_model" not in st.session_state:
    st.session_state["reference_model"] = None

st.set_page_config(
    page_title="GeoAVO - Quantitative Interpretation",
    layout="wide"
)

st.title("GeoAVO – Quantitative Interpretation")
st.subheader("AVO Modeling: Shuey versus Exact Zoeppritz")

# --------------------------------------------------
# 1. INPUT ELASTIC PARAMETERS
# --------------------------------------------------

st.sidebar.header("Upper Layer")

vp1 = st.sidebar.number_input(
    "Vp1 (m/s)", 2000, 5000, 3000
)

vs1 = st.sidebar.number_input(
    "Vs1 (m/s)", 500, 3000, 1500
)

rho1 = st.sidebar.number_input(
    "Density1 (g/cc)", 1.8, 3.0, 2.3
)

st.sidebar.header("Lower Layer")

vp2 = st.sidebar.number_input(
    "Vp2 (m/s)", 2000, 5000, 3500
)

vs2 = st.sidebar.number_input(
    "Vs2 (m/s)", 500, 3000, 1800
)

rho2 = st.sidebar.number_input(
    "Density2 (g/cc)", 1.8, 3.0, 2.4
)

max_angle = st.sidebar.slider(
    "Maximum incidence angle",
    10, 60, 40
)

# --------------------------------------------------
# 2. SHUEY COEFFICIENTS
# --------------------------------------------------

vp_avg = (vp1 + vp2) / 2
vs_avg = (vs1 + vs2) / 2
rho_avg = (rho1 + rho2) / 2

dvp = (vp2 - vp1) / vp_avg
dvs = (vs2 - vs1) / vs_avg
drho = (rho2 - rho1) / rho_avg

A = 0.5 * (dvp + drho)

B = (
    0.5 * dvp
    - 2 * (vs_avg / vp_avg)**2
    * (2 * dvs + drho)
)

C = 0.5 * dvp

# --------------------------------------------------
# 3. EXACT ZOEPPRITZ PP REFLECTION
# --------------------------------------------------

def zoeppritz_pp(theta_deg, vp1, vs1, rho1,
                 vp2, vs2, rho2):

    theta = np.radians(theta_deg)

    # Ray parameter
    p = np.sin(theta) / vp1

    # Vertical slownesses
    q1p = np.sqrt((1 / vp1**2 - p**2) + 0j)
    q1s = np.sqrt((1 / vs1**2 - p**2) + 0j)

    q2p = np.sqrt((1 / vp2**2 - p**2) + 0j)
    q2s = np.sqrt((1 / vs2**2 - p**2) + 0j)

    def wave_column(vp, vs, rho, q, wave, direction):

        mu = rho * vs**2
        lam = rho * vp**2 - 2 * mu

        if wave == "P":

            ux = p
            uz = direction * q

            sxz = -2 * mu * p * direction * q

            szz = -lam / vp**2 - 2 * mu * q**2

        else:

            ux = -direction * q
            uz = p

            sxz = mu * (q**2 - p**2)

            szz = -2 * mu * direction * p * q

        return np.array([
            ux,
            uz,
            sxz,
            szz
        ], dtype=complex)

    # Incident P wave
    incident = wave_column(
        vp1, vs1, rho1, q1p, "P", 1
    )

    # Reflected waves
    reflected_p = wave_column(
        vp1, vs1, rho1, q1p, "P", -1
    )

    reflected_sv = wave_column(
        vp1, vs1, rho1, q1s, "SV", -1
    )

    # Transmitted waves
    transmitted_p = wave_column(
        vp2, vs2, rho2, q2p, "P", 1
    )

    transmitted_sv = wave_column(
        vp2, vs2, rho2, q2s, "SV", 1
    )

    # Boundary conditions:
    # Continuity of displacement and stress

    matrix = np.column_stack([
        reflected_p,
        reflected_sv,
        -transmitted_p,
        -transmitted_sv
    ])

    solution = np.linalg.solve(matrix, -incident)

    # First coefficient is reflected PP amplitude
    return solution[0]


# --------------------------------------------------
# 4. CALCULATE REFLECTION COEFFICIENTS
# --------------------------------------------------

angles = np.linspace(0, max_angle, 150)

theta = np.radians(angles)

# Shuey 2-Term
R2 = A + B * np.sin(theta)**2

# Shuey 3-Term
R3 = (
    A
    + B * np.sin(theta)**2
    + C * (np.tan(theta)**2 - np.sin(theta)**2)
)

# Exact Zoeppritz
R_zoeppritz = np.array([
    zoeppritz_pp(
        angle,
        vp1, vs1, rho1,
        vp2, vs2, rho2
    )
    for angle in angles
])

# Keep the full complex Zoeppritz result for physics/diagnostics,
# but use its real component in the reflectivity-amplitude plot.
R_zoeppritz_real = np.asarray(R_zoeppritz).real.astype(float)
R_zoeppritz_imag = np.asarray(R_zoeppritz).imag.astype(float)

# --------------------------------------------------
# 5. DISPLAY RESULTS
# --------------------------------------------------

st.markdown("### Shuey Coefficients")

col1, col2, col3 = st.columns(3)

col1.metric("Intercept (A)", f"{A:.4f}")
col2.metric("Gradient (B)", f"{B:.4f}")
col3.metric("Curvature (C)", f"{C:.4f}")

# --------------------------------------------------
# 6. COMPARE THREE FORMULATIONS
# --------------------------------------------------
# Initialize reference curves
if "reference_curves" not in st.session_state:
    st.session_state["reference_curves"] = None

# Save current curves as reference
if st.button("Save Current Curves as Reference"):

    st.session_state["reference_curves"] = {
        "R2": R2.copy(),
        "R3": R3.copy(),
        "Rzoep": R_zoeppritz_real.copy(),
        "angles": angles.copy()
    }

    st.success("Reference curves saved!")
st.markdown("### PP Reflection Coefficient Comparison")

# ==========================================
# REFLECTIVITY VS ANGLE
# ==========================================

fig = go.Figure()

# Reference curves
if st.session_state["reference_curves"] is not None:

    ref = st.session_state["reference_curves"]

    fig.add_trace(go.Scatter(
        x=ref["angles"],
        y=np.asarray(ref["R2"]).real.astype(float),
        mode="lines",
        name="Reference - Shuey 2-term",
        line=dict(dash="dash")
    ))

    fig.add_trace(go.Scatter(
        x=ref["angles"],
        y=np.asarray(ref["R3"]).real.astype(float),
        mode="lines",
        name="Reference - Shuey 3-term",
        line=dict(dash="dash")
    ))

    fig.add_trace(go.Scatter(
        x=ref["angles"],
        y=np.asarray(ref["Rzoep"]).real.astype(float),
        mode="lines",
        name="Reference - Zoeppritz",
        line=dict(dash="dash")
    ))

# Current curves
fig.add_trace(go.Scatter(
    x=angles,
    y=R2,
    mode="lines",
    name="Current - Shuey 2-term"
))

fig.add_trace(go.Scatter(
    x=angles,
    y=R3,
    mode="lines",
    name="Current - Shuey 3-term"
))

fig.add_trace(go.Scatter(
    x=angles,
    y=R_zoeppritz_real,
    mode="lines",
    name="Current - Zoeppritz"
))

fig.update_layout(
    title="Reflectivity versus Angle",
    xaxis_title="Incident Angle (degrees)",
    yaxis_title="Reflection Coefficient (Rpp)",
    template="plotly_white",
    height=550,
    hovermode="x unified"
)

st.plotly_chart(fig, use_container_width=True)


#------------------------------------------------
# 7. ZOEPPRITZ IMAGINARY COMPONENT
# --------------------------------------------------

fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=angles,
    y=R_zoeppritz_imag,
    mode="lines",
    name="Zoeppritz Imaginary Component"
))

fig2.update_layout(
    title="Zoeppritz PP Imaginary Component",
    xaxis_title="Incidence Angle (degrees)",
    yaxis_title="Imaginary Reflectivity",
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)

# --------------------------------------------------
# 8. AVO CROSSPLOT - EXPLICIT ZERO AXES
# -------------------------------------------------

st.markdown("### AVO Intercept versus Gradient")

fig3 = go.Figure()

# Reference model
if st.session_state["reference_model"] is not None:

    ref = st.session_state["reference_model"]

    fig3.add_trace(go.Scatter(
        x=[ref["A"]],
        y=[ref["B"]],
        mode="markers+text",
        name="Reference Model",
        text=["Reference"],
        textposition="top center",
        marker=dict(size=14, symbol="diamond")
    ))

# Current model
fig3.add_trace(go.Scatter(
    x=[A],
    y=[B],
    mode="markers+text",
    name="Current Model",
    text=["Current"],
    textposition="top center",
    marker=dict(size=14)
))

# Symmetrical limits around zero
all_A = [A]
all_B = [B]

if st.session_state["reference_model"] is not None:
    all_A.append(ref["A"])
    all_B.append(ref["B"])

xmax = max(0.02, max(abs(v) for v in all_A) * 1.3)
ymax = max(0.02, max(abs(v) for v in all_B) * 1.3)

# Explicit horizontal and vertical axes
fig3.add_shape(
    type="line",
    x0=-xmax,
    x1=xmax,
    y0=0,
    y1=0,
    line=dict(color="black", width=3),
    layer="above"
)

fig3.add_shape(
    type="line",
    x0=0,
    x1=0,
    y0=-ymax,
    y1=ymax,
    line=dict(color="black", width=3),
    layer="above"
)

# Origin marker
fig3.add_trace(go.Scatter(
    x=[0],
    y=[0],
    mode="markers+text",
    name="Origin (0,0)",
    text=["(0,0)"],
    textposition="bottom right",
    marker=dict(
        size=10,
        symbol="circle-open",
        line=dict(color="black", width=2)
    )
))

fig3.update_layout(
    title="AVO Intercept versus Gradient",

    xaxis=dict(
        title="Intercept (A)",
        range=[-xmax, xmax],
        showgrid=True,
        zeroline=False,
        showline=True
    ),

    yaxis=dict(
        title="Gradient (B)",
        range=[-ymax, ymax],
        showgrid=True,
        zeroline=False,
        showline=True
    ),

    template="plotly_white",
    height=600,
    hovermode="closest"
)

st.plotly_chart(fig3, use_container_width=True)


st.markdown("### AVO Intercept versus Gradient")


# --------------------------------------------------
# 9. COEFFICIENT DIFFERENCES
# --------------------------------------------------

if st.session_state["reference_model"] is not None:

    ref = st.session_state["reference_model"]

    st.markdown("### Coefficient Differences")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Delta Intercept",
        f"{A-ref['A']:.4f}"
    )

    col2.metric(
        "Delta Gradient",
        f"{B-ref['B']:.4f}"
    )

    col3.metric(
        "Delta Curvature",
        f"{C-ref['C']:.4f}"
    )


    
