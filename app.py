# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 13:08:01 2026

import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit", "plotly"])
subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py"])

@author: Angel Zea
"""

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
