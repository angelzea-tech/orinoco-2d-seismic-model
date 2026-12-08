# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 13:08:01 2026

import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit", "plotly"])
subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py"])

@author: Angel Zea
"""
import struct
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="Orinoco Heavy Oil Belt — 2D Seismic & AVO Model",
    page_icon="🛢️",
    layout="wide",
)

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
    """Pure-Python/NumPy SEG-Y Rev 1 reader (zero C-library dependencies)."""
    with open(filepath, "rb") as f:
        raw = f.read()

    # Binary header (bytes 3200-3600, big-endian)
    dt_us = struct.unpack(">H", raw[3216:3218])[0]
    ns = struct.unpack(">H", raw[3220:3222])[0]
    fmt = struct.unpack(">H", raw[3224:3226])[0]

    trace_bytes = 240 + ns * 4
    n_traces = (len(raw) - 3600) // trace_bytes

    data = np.zeros((ns, n_traces), dtype=np.float32)
    x_m = np.zeros(n_traces, dtype=np.float64)

    for i in range(n_traces):
        offset = 3600 + i * trace_bytes
        # Read CDP_X (Bytes 181-184 -> 0-based offset 180:184) & SourceGroupScalar (70:72)
        scalar = struct.unpack(">h", raw[offset + 70 : offset + 72])[0]
        cdp_x = struct.unpack(">i", raw[offset + 180 : offset + 184])[0]
        if scalar < 0:
            x_m[i] = cdp_x / abs(scalar)
        elif scalar > 0:
            x_m[i] = cdp_x * scalar
        else:
            x_m[i] = cdp_x

        trace_raw = raw[offset + 240 : offset + trace_bytes]
        if fmt == 1:  # IBM 32-bit float
            ibm_vals = np.frombuffer(trace_raw, dtype=">u4")
            data[:, i] = ibm_to_ieee(ibm_vals)
        else:         # IEEE 32-bit float (fmt == 5)
            data[:, i] = np.frombuffer(trace_raw, dtype=">f4")

    dt_ms = dt_us / 1000.0
    twt_ms = np.arange(ns) * dt_ms
    return data, twt_ms, x_m

import streamlit as st
import numpy as np
import pandas as pd
import segyio
import plotly.graph_objects as go

st.set_page_config(page_title="Orinoco Belt 2D Seismic & AVO Model", layout="wide")
st.title("Orinoco Heavy Oil Belt — 2D Forward Seismic & AVO Model (0–1,250 m TD)")
st.markdown(
    "Interactive 2D synthetic section of the **Oficina Formation** showing fluvial-estuarine channel belts, "
    "gravity-segregated top-water over extra-heavy oil, clay-plug barriers, and calibration wells."
)

# Sidebar controls
datasets = {
    "Full-Stack Synthetic Seismic (42 Hz)": ("orinoco_0_to_TD_seismic.sgy", "RdBu_r", "Amplitude"),
    "AVO Gradient (B) — Fluid & Shear Contrast": ("orinoco_AVO_Gradient_B.sgy", "RdBu_r", "Gradient (B)"),
    "AVO Intercept (A) — Normal Reflectivity": ("orinoco_AVO_Intercept_A.sgy", "RdBu_r", "Intercept (A)"),
    "Starting Velocity Model (Vp0, m/s)": ("orinoco_start_velocity.sgy", "Jet", "Vp0 (m/s)"),
    "Starting Density Model (Rho0, g/cc)": ("orinoco_start_density.sgy", "Viridis", "Rho0 (g/cc)"),
}

choice = st.sidebar.selectbox("Select 2D Volume:", list(datasets.keys()))
gain = st.sidebar.slider("Display Color Gain (Clip Percentile):", 85, 100, 98)
show_wells = st.sidebar.checkbox("Overlay Calibration Wells (Well-A & Well-B)", value=True)

sgy_file, cmap, colorbar_label = datasets[choice]

# Load SEG-Y data & coordinates directly from trace headers
with segyio.open(sgy_file, "r", ignore_geometry=True) as f:
    data = segyio.tools.collect(f.trace[:]).T  # Shape: (nt, nx)
    twt_ms = f.samples
    x_m = np.array([f.header[i][segyio.TraceField.CDP_X] for i in range(f.tracecount)])

# Set symmetric color limits for seismic/AVO vs sequential limits for Vp/Rho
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
        hovertemplate="Distance X: %{x} m<br>TWT: %{y} ms<br>Value: %{z:.4f}<extra></extra>",
    )
)

if show_wells:
    fig.add_vline(x=1500, line_dash="dash", line_color="cyan", line_width=2,
                  annotation_text="Well_A_Target (1500 m)", annotation_position="top left")
    fig.add_vline(x=2600, line_dash="dash", line_color="lime", line_width=2,
                  annotation_text="Well_B_ClayPlug (2600 m)", annotation_position="top right")

fig.update_yaxes(autorange="reversed", title="Two-Way Traveltime (ms)")
fig.update_xaxes(title="Lateral Distance X (m)")
fig.update_layout(height=620, margin=dict(l=20, r=20, t=40, b=20))

st.plotly_chart(fig, use_container_width=True)

# Download buttons for raw SEG-Y & LAS files
st.subheader("Download Raw Model Files (OpendTect / Petrel Ready)")
col1, col2, col3 = st.columns(3)
with col1:
    with open(sgy_file, "rb") as f:
        st.download_button(f"Download {sgy_file}", f, file_name=sgy_file)
with col2:
    with open("Well_A_Target.las", "rb") as f:
        st.download_button("Download Well_A_Target.las", f, file_name="Well_A_Target.las")
with col3:
    with open("Well_B_ClayPlug.las", "rb") as f:
        st.download_button("Download Well_B_ClayPlug.las", f, file_name="Well_B_ClayPlug.las")
