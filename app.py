import streamlit as st
import pandas as pd
import json
import numpy as np
import plotly.graph_objects as go
from math import cos, sin, radians, ceil, sqrt
from pathlib import Path


# ==================================================
# Page setup
# ==================================================
st.set_page_config(
    page_title="Urban Visual Comfort Mapper",
    layout="wide"
)

st.title("Urban Visual Comfort Mapper")



# ==================================================
# SECTION QUICK START HELP
# ==================================================
with st.expander("How to use this app", expanded=False):
    st.markdown(
        """
        **Workflow**

        1. Set the site dimensions from the sidebar.
        2. Define buildings and green spaces in the editable input tables.
        3. Check the geometry using **Geometry Checks**.
        4. Adjust the sensor grid if needed.
        5. Select the visual comfort metric.
        6. View the façade heatmap in the 3D model.
        7. Export the layout, sensor features, or prediction results.

        **Coordinate convention**

        - **+X** = East  
        - **+Y** = North  
        - **+Z** = Height  
        """
    )




# ==================================================
# SECTION FINAL UI POLISH
# ==================================================
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1550px;
    }

    h1 {
        font-size: 2.25rem !important;
        font-weight: 750 !important;
        margin-bottom: 0.3rem !important;
    }

    h2, h3 {
        margin-top: 1.0rem !important;
        margin-bottom: 0.55rem !important;
    }

    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        margin-top: 0.8rem !important;
    }

    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 0.75rem;
        padding: 0.55rem 0.7rem;
        margin-bottom: 0.35rem;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.76rem !important;
        color: #aeb4bb !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.25rem !important;
        line-height: 1.2 !important;
    }

    .stDownloadButton button,
    div[data-testid="stButton"] > button {
        width: 100%;
        border-radius: 0.65rem;
        min-height: 2.6rem;
        font-weight: 650;
    }

    div[data-testid="stSelectbox"] {
        margin-bottom: 0.55rem;
    }

    div[data-testid="stSlider"] {
        padding-top: 0.2rem;
        padding-bottom: 0.2rem;
    }

    [data-testid="stPlotlyChart"] {
        border-radius: 1rem;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08);
    }

    details {
        border-radius: 0.75rem !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 0.65rem 0.65rem 0 0;
        padding: 0.45rem 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==================================================
# SECTION UI POLISH
# ==================================================
st.markdown(
    """
    <style>
    /* Main page spacing */
    .block-container {
        padding-top: 2.0rem;
        padding-bottom: 2.0rem;
        max-width: 1500px;
    }

    /* Main title */
    h1 {
        font-size: 2.4rem !important;
        line-height: 1.15 !important;
        margin-bottom: 0.3rem !important;
    }

    /* Section headers */
    h2, h3 {
        margin-top: 1.1rem !important;
        margin-bottom: 0.7rem !important;
    }

    /* Captions */
    .stCaption {
        color: #9aa0a6 !important;
    }

    /* Compact metrics */
    [data-testid="stMetric"] {
        background-color: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.08);
        padding: 0.65rem 0.75rem;
        border-radius: 0.75rem;
        margin-bottom: 0.45rem;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        color: #b8bcc2 !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.35rem !important;
        line-height: 1.2 !important;
    }

    
    /* Output UI cleanup */
    div[data-testid="stSelectbox"] {
        margin-bottom: 0.6rem;
    }

    div[data-testid="stButton"] > button {
        border-radius: 0.7rem;
        min-height: 2.8rem;
        font-weight: 700;
    }


    /* Buttons */
    .stDownloadButton button {
        width: 100%;
        border-radius: 0.6rem;
    }

    /* Data editors */
    [data-testid="stDataFrame"] {
        border-radius: 0.75rem;
    }

    /* Expander styling */
    details {
        border-radius: 0.75rem !important;
    }

    /* Make radio options a bit cleaner */
    div[role="radiogroup"] label {
        margin-bottom: 0.15rem;
    }

    /* Plotly chart container */
    [data-testid="stPlotlyChart"] {
        border-radius: 1rem;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# Geometry helper functions
# ==================================================
def rectangle_vertices(center_x, center_y, length, width, rotation_deg):
    """
    Create four XY vertices of a rotated rectangle.

    Coordinate convention:
    +X = East
    +Y = North
    +Z = Height
    """

    theta = radians(rotation_deg)

    rotation_matrix = np.array([
        [cos(theta), -sin(theta)],
        [sin(theta),  cos(theta)]
    ])

    local_vertices = np.array([
        [-length / 2, -width / 2],
        [ length / 2, -width / 2],
        [ length / 2,  width / 2],
        [-length / 2,  width / 2],
    ])

    rotated_vertices = local_vertices @ rotation_matrix.T
    translated_vertices = rotated_vertices + np.array([center_x, center_y])

    return translated_vertices


def add_building_mesh(fig, row):
    """Add one rectangular building mass to the 3D scene."""

    footprint = rectangle_vertices(
        center_x=row["center_x"],
        center_y=row["center_y"],
        length=row["length"],
        width=row["width"],
        rotation_deg=row["rotation_deg"]
    )

    height = row["height"]

    bottom_vertices = np.column_stack([footprint, np.zeros(4)])
    top_vertices = np.column_stack([footprint, np.full(4, height)])
    vertices = np.vstack([bottom_vertices, top_vertices])

    x = vertices[:, 0]
    y = vertices[:, 1]
    z = vertices[:, 2]

    # Triangles for rectangular prism
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 6, 7, 4, 5, 5, 6, 6, 7, 7, 4]
    k = [2, 3, 5, 6, 5, 1, 6, 2, 7, 3, 4, 0]

    fig.add_trace(go.Mesh3d(
        x=x,
        y=y,
        z=z,
        i=i,
        j=j,
        k=k,
        color="lightgray",
        opacity=0.75,
        name=str(row["building_id"]),
        hovertemplate=(
            f"<b>{row['building_id']}</b><br>"
            f"Center X: {row['center_x']} m<br>"
            f"Center Y: {row['center_y']} m<br>"
            f"Length: {row['length']} m<br>"
            f"Width: {row['width']} m<br>"
            f"Height: {row['height']} m<br>"
            f"Rotation: {row['rotation_deg']}°"
            "<extra></extra>"
        ),
        showlegend=False
    ))

    # Building edges
    edge_pairs = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    edge_x = []
    edge_y = []
    edge_z = []

    for a, b in edge_pairs:
        edge_x += [x[a], x[b], None]
        edge_y += [y[a], y[b], None]
        edge_z += [z[a], z[b], None]

    fig.add_trace(go.Scatter3d(
        x=edge_x,
        y=edge_y,
        z=edge_z,
        mode="lines",
        line=dict(color="black", width=3),
        hoverinfo="skip",
        showlegend=False
    ))


def add_green_space(fig, row):
    """Add one green-space rectangle to the site."""

    footprint = rectangle_vertices(
        center_x=row["center_x"],
        center_y=row["center_y"],
        length=row["length"],
        width=row["width"],
        rotation_deg=row["rotation_deg"]
    )

    x = footprint[:, 0]
    y = footprint[:, 1]
    z = np.full(4, 0.08)

    fig.add_trace(go.Mesh3d(
        x=x,
        y=y,
        z=z,
        i=[0, 0],
        j=[1, 2],
        k=[2, 3],
        color="green",
        opacity=0.70,
        name=str(row["green_id"]),
        hovertemplate=(
            f"<b>{row['green_id']}</b><br>"
            f"Center X: {row['center_x']} m<br>"
            f"Center Y: {row['center_y']} m<br>"
            f"Length: {row['length']} m<br>"
            f"Width: {row['width']} m<br>"
            f"Rotation: {row['rotation_deg']}°"
            "<extra></extra>"
        ),
        showlegend=False
    ))

    fig.add_trace(go.Scatter3d(
        x=list(x) + [x[0]],
        y=list(y) + [y[0]],
        z=list(z) + [z[0]],
        mode="lines",
        line=dict(color="darkgreen", width=5),
        hoverinfo="skip",
        showlegend=False
    ))


def add_north_arrow(fig, site_width, site_depth):
    """
    Add a compass-style 3D north marker inside the scene.

    Coordinate convention:
    +X = East
    +Y = North
    +Z = Height

    This marker is part of the 3D scene, so it rotates, pans,
    and zooms together with the urban model.
    """

    # Position near the south-west corner of the site
    x0 = site_width * 0.06
    y0 = site_depth * 0.08
    z0 = 0.6

    # Marker size
    size = min(site_width, site_depth) * 0.055

    # Compass geometry in XY plane
    tip = np.array([x0, y0 + size, z0])
    center = np.array([x0, y0, z0])
    left = np.array([x0 - size * 0.45, y0 - size * 0.65, z0])
    right = np.array([x0 + size * 0.45, y0 - size * 0.65, z0])

    # Left white triangle
    fig.add_trace(go.Mesh3d(
        x=[left[0], center[0], tip[0]],
        y=[left[1], center[1], tip[1]],
        z=[left[2], center[2], tip[2]],
        i=[0],
        j=[1],
        k=[2],
        color="white",
        opacity=1.0,
        hovertemplate="North marker<extra></extra>",
        showlegend=False
    ))

    # Right black triangle
    fig.add_trace(go.Mesh3d(
        x=[center[0], right[0], tip[0]],
        y=[center[1], right[1], tip[1]],
        z=[center[2], right[2], tip[2]],
        i=[0],
        j=[1],
        k=[2],
        color="black",
        opacity=1.0,
        hovertemplate="North marker<extra></extra>",
        showlegend=False
    ))

    # Outer outline - white background line for visibility in dark mode
    outline_x = [left[0], tip[0], right[0], left[0], None]
    outline_y = [left[1], tip[1], right[1], left[1], None]
    outline_z = [left[2] + 0.03, tip[2] + 0.03, right[2] + 0.03, left[2] + 0.03, None]

    fig.add_trace(go.Scatter3d(
        x=outline_x,
        y=outline_y,
        z=outline_z,
        mode="lines",
        line=dict(color="white", width=8),
        hoverinfo="skip",
        showlegend=False
    ))

    # Outer outline - black final line
    fig.add_trace(go.Scatter3d(
        x=outline_x,
        y=outline_y,
        z=outline_z,
        mode="lines",
        line=dict(color="black", width=3),
        hoverinfo="skip",
        showlegend=False
    ))

    # Middle separator line
    fig.add_trace(go.Scatter3d(
        x=[center[0], tip[0]],
        y=[center[1], tip[1]],
        z=[center[2] + 0.05, tip[2] + 0.05],
        mode="lines",
        line=dict(color="black", width=4),
        hoverinfo="skip",
        showlegend=False
    ))

    # N label
    fig.add_trace(go.Scatter3d(
        x=[tip[0]],
        y=[tip[1] + size * 0.25],
        z=[tip[2] + 0.2],
        mode="text",
        text=["N"],
        textfont=dict(size=22, color="white"),
        hoverinfo="skip",
        showlegend=False
    ))

    # Black shadow behind N for readability
    fig.add_trace(go.Scatter3d(
        x=[tip[0]],
        y=[tip[1] + size * 0.25],
        z=[tip[2] + 0.18],
        mode="text",
        text=["N"],
        textfont=dict(size=22, color="black"),
        hoverinfo="skip",
        showlegend=False
    ))

def make_3d_figure(site_width, site_depth, buildings_df, greens_df):
    """
    Create the full 3D urban scene.

    Coordinate convention:
    +X = East
    +Y = North
    +Z = Height
    """

    fig = go.Figure()

    # -----------------------------
    # Site ground plane
    # -----------------------------
    fig.add_trace(go.Mesh3d(
        x=[0, site_width, site_width, 0],
        y=[0, 0, site_depth, site_depth],
        z=[0, 0, 0, 0],
        i=[0, 0],
        j=[1, 2],
        k=[2, 3],
        color="lightblue",
        opacity=0.18,
        name="Site",
        hovertemplate="Site boundary<extra></extra>",
        showlegend=False
    ))

    # -----------------------------
    # Site boundary
    # -----------------------------
    fig.add_trace(go.Scatter3d(
        x=[0, site_width, site_width, 0, 0],
        y=[0, 0, site_depth, site_depth, 0],
        z=[0, 0, 0, 0, 0],
        mode="lines",
        line=dict(color="blue", width=5),
        hoverinfo="skip",
        showlegend=False
    ))

    # -----------------------------
    # North arrow
    # -----------------------------
    add_north_arrow(fig, site_width, site_depth)

    # -----------------------------
    # Green spaces
    # -----------------------------
    for _, row in greens_df.iterrows():
        if row["length"] > 0 and row["width"] > 0:
            add_green_space(fig, row)

    # -----------------------------
    # Buildings
    # -----------------------------
    for _, row in buildings_df.iterrows():
        if row["length"] > 0 and row["width"] > 0 and row["height"] > 0:
            add_building_mesh(fig, row)

    if len(buildings_df) > 0:
        max_building_height = float(buildings_df["height"].max())
    else:
        max_building_height = 10.0

    fig.update_layout(
        height=720,
        margin=dict(l=0, r=0, t=20, b=0),
        scene=dict(
            xaxis=dict(
                title="X (m)",
                range=[-5, site_width + 5],
                backgroundcolor="rgba(245,245,245,0.6)"
            ),
            yaxis=dict(
                title="Y (m)",
                range=[-5, site_depth + 5],
                backgroundcolor="rgba(245,245,245,0.6)"
            ),
            zaxis=dict(
                title="Z (m)",
                range=[0, max(10, max_building_height + 10)],
                backgroundcolor="rgba(245,245,245,0.6)"
            ),
            aspectmode="data"
        )
    )

    return fig


# ==================================================
# Default table generators
# ==================================================
def generate_default_buildings(n_buildings, site_width, site_depth):
    """Generate sample building rows."""

    columns = [
        "building_id",
        "center_x",
        "center_y",
        "length",
        "width",
        "height",
        "rotation_deg"
    ]

    if n_buildings <= 0:
        return pd.DataFrame(columns=columns)

    grid_cols = ceil(sqrt(n_buildings))
    grid_rows = ceil(n_buildings / grid_cols)

    rows = []

    for idx in range(n_buildings):
        col = idx % grid_cols
        row = idx // grid_cols

        center_x = (col + 1) * site_width / (grid_cols + 1)
        center_y = (row + 1) * site_depth / (grid_rows + 1)

        rows.append({
            "building_id": f"B{idx + 1:02d}",
            "center_x": round(center_x, 2),
            "center_y": round(center_y, 2),
            "length": 18.0,
            "width": 12.0,
            "height": 18.0,
            "rotation_deg": 0.0
        })

    return pd.DataFrame(rows)


def generate_default_greens(n_greens, site_width, site_depth):
    """Generate sample green-space rows."""

    columns = [
        "green_id",
        "center_x",
        "center_y",
        "length",
        "width",
        "rotation_deg"
    ]

    if n_greens <= 0:
        return pd.DataFrame(columns=columns)

    rows = []

    for idx in range(n_greens):
        rows.append({
            "green_id": f"G{idx + 1:02d}",
            "center_x": round(site_width * (0.25 + 0.18 * idx), 2),
            "center_y": round(site_depth * 0.75, 2),
            "length": 16.0,
            "width": 10.0,
            "rotation_deg": 0.0
        })

    return pd.DataFrame(rows)


def resize_table(existing_df, default_df, target_n):
    """Resize editable table while preserving existing edited rows."""

    if existing_df is None or len(existing_df) == 0:
        return default_df.copy()

    existing_df = existing_df.copy()

    if len(existing_df) > target_n:
        return existing_df.iloc[:target_n].reset_index(drop=True)

    if len(existing_df) < target_n:
        extra_rows = default_df.iloc[len(existing_df):].copy()
        return pd.concat([existing_df, extra_rows], ignore_index=True)

    return existing_df.reset_index(drop=True)


# ==================================================
# Sidebar inputs
# ==================================================

# ==================================================
# PROJECT LAYOUT SAVE/LOAD
# ==================================================
if "site_width_value" not in st.session_state:
    st.session_state.site_width_value = 100.0

if "site_depth_value" not in st.session_state:
    st.session_state.site_depth_value = 100.0

if "n_buildings_value" not in st.session_state:
    st.session_state.n_buildings_value = 5

if "n_greens_value" not in st.session_state:
    st.session_state.n_greens_value = 1

st.sidebar.header("Project")

uploaded_layout = st.sidebar.file_uploader(
    "Load layout JSON",
    type=["json"],
    key="load_layout_json"
)

if uploaded_layout is not None:
    try:
        layout_bytes = uploaded_layout.getvalue()
        layout_hash = hash(layout_bytes)

        if st.session_state.get("loaded_layout_hash") != layout_hash:
            layout_data = json.loads(layout_bytes.decode("utf-8"))

            st.session_state.site_width_value = float(
                layout_data.get("site_width", st.session_state.site_width_value)
            )
            st.session_state.site_depth_value = float(
                layout_data.get("site_depth", st.session_state.site_depth_value)
            )

            loaded_buildings = pd.DataFrame(layout_data.get("buildings", []))
            loaded_greens = pd.DataFrame(layout_data.get("green_spaces", []))

            if len(loaded_buildings) > 0:
                st.session_state.buildings_df = loaded_buildings
                st.session_state.n_buildings_value = len(loaded_buildings)

            if len(loaded_greens) > 0:
                st.session_state.greens_df = loaded_greens
                st.session_state.n_greens_value = len(loaded_greens)
            else:
                st.session_state.greens_df = loaded_greens
                st.session_state.n_greens_value = 0

            st.session_state.loaded_layout_hash = layout_hash
            st.sidebar.success("Layout loaded.")
            st.rerun()

    except Exception as e:
        st.sidebar.error(f"Could not load layout: {e}")




# ==================================================
# SECTION SAMPLE LAYOUT TEMPLATES
# ==================================================
st.sidebar.header("Sample Templates")

template_name = st.sidebar.selectbox(
    "Choose a sample urban layout",
    [
        "None",
        "Central park with surrounding blocks",
        "Dense urban block",
        "Tower layout",
        "Courtyard-like layout"
    ],
    key="sample_layout_template"
)

if st.sidebar.button("Load selected template", key="load_sample_template_button"):

    if template_name == "Central park with surrounding blocks":
        st.session_state.site_width_value = 100.0
        st.session_state.site_depth_value = 100.0

        st.session_state.buildings_df = pd.DataFrame([
            {"building_id": "B01", "center_x": 25, "center_y": 25, "length": 20, "width": 14, "height": 18, "rotation_deg": 0},
            {"building_id": "B02", "center_x": 75, "center_y": 25, "length": 20, "width": 14, "height": 18, "rotation_deg": 0},
            {"building_id": "B03", "center_x": 25, "center_y": 75, "length": 20, "width": 14, "height": 24, "rotation_deg": 0},
            {"building_id": "B04", "center_x": 75, "center_y": 75, "length": 20, "width": 14, "height": 24, "rotation_deg": 0},
        ])

        st.session_state.greens_df = pd.DataFrame([
            {"green_id": "G01", "center_x": 50, "center_y": 50, "length": 22, "width": 18, "rotation_deg": 0},
        ])

    elif template_name == "Dense urban block":
        # Geometry-safe dense layout inside a 100 × 100 m site
        st.session_state.site_width_value = 100.0
        st.session_state.site_depth_value = 100.0

        st.session_state.buildings_df = pd.DataFrame([
            {"building_id": "B01", "center_x": 15, "center_y": 25, "length": 14, "width": 12, "height": 18, "rotation_deg": 0},
            {"building_id": "B02", "center_x": 38, "center_y": 25, "length": 14, "width": 12, "height": 24, "rotation_deg": 0},
            {"building_id": "B03", "center_x": 61, "center_y": 25, "length": 14, "width": 12, "height": 30, "rotation_deg": 0},
            {"building_id": "B04", "center_x": 84, "center_y": 25, "length": 14, "width": 12, "height": 21, "rotation_deg": 0},
            {"building_id": "B05", "center_x": 25, "center_y": 60, "length": 18, "width": 14, "height": 27, "rotation_deg": 0},
            {"building_id": "B06", "center_x": 52, "center_y": 60, "length": 18, "width": 14, "height": 18, "rotation_deg": 0},
            {"building_id": "B07", "center_x": 79, "center_y": 60, "length": 18, "width": 14, "height": 33, "rotation_deg": 0},
        ])

        st.session_state.greens_df = pd.DataFrame([
            {"green_id": "G01", "center_x": 50, "center_y": 85, "length": 24, "width": 8, "rotation_deg": 0},
        ])

    elif template_name == "Tower layout":
        st.session_state.site_width_value = 120.0
        st.session_state.site_depth_value = 120.0

        st.session_state.buildings_df = pd.DataFrame([
            {"building_id": "B01", "center_x": 30, "center_y": 30, "length": 16, "width": 16, "height": 45, "rotation_deg": 0},
            {"building_id": "B02", "center_x": 90, "center_y": 30, "length": 16, "width": 16, "height": 36, "rotation_deg": 0},
            {"building_id": "B03", "center_x": 30, "center_y": 90, "length": 16, "width": 16, "height": 42, "rotation_deg": 0},
            {"building_id": "B04", "center_x": 90, "center_y": 90, "length": 16, "width": 16, "height": 30, "rotation_deg": 0},
            {"building_id": "B05", "center_x": 60, "center_y": 60, "length": 14, "width": 14, "height": 24, "rotation_deg": 0},
        ])

        st.session_state.greens_df = pd.DataFrame([
            {"green_id": "G01", "center_x": 60, "center_y": 82, "length": 24, "width": 12, "rotation_deg": 0},
            {"green_id": "G02", "center_x": 60, "center_y": 38, "length": 24, "width": 12, "rotation_deg": 0},
        ])

    elif template_name == "Courtyard-like layout":
        st.session_state.site_width_value = 100.0
        st.session_state.site_depth_value = 100.0

        # Non-overlapping courtyard layout:
        # horizontal bars stop before the vertical bars,
        # so the corners do not overlap.
        st.session_state.buildings_df = pd.DataFrame([
            {"building_id": "B01", "center_x": 50, "center_y": 18, "length": 46, "width": 12, "height": 18, "rotation_deg": 0},
            {"building_id": "B02", "center_x": 50, "center_y": 82, "length": 46, "width": 12, "height": 18, "rotation_deg": 0},
            {"building_id": "B03", "center_x": 18, "center_y": 50, "length": 12, "width": 46, "height": 21, "rotation_deg": 0},
            {"building_id": "B04", "center_x": 82, "center_y": 50, "length": 12, "width": 46, "height": 21, "rotation_deg": 0},
        ])

        st.session_state.greens_df = pd.DataFrame([
            {"green_id": "G01", "center_x": 50, "center_y": 50, "length": 24, "width": 24, "rotation_deg": 0},
        ])

    if template_name != "None":
        st.session_state.n_buildings_value = len(st.session_state.buildings_df)
        st.session_state.n_greens_value = len(st.session_state.greens_df)

        # Clear old editor widget states so new template data appears cleanly.
        for key in ["building_editor", "green_editor"]:
            if key in st.session_state:
                del st.session_state[key]

        st.sidebar.success(f"Loaded template: {template_name}")
        st.rerun()



st.sidebar.header("Site Settings")

site_width = st.sidebar.number_input(
    "Site width / East-West dimension (m)",
    min_value=10.0, 
    max_value=1000.0,
    value=100.0,
    step=5.0
)

site_depth = st.sidebar.number_input(
    "Site depth / North-South dimension (m)",
    min_value=10.0,
    max_value=1000.0,
    step=5.0,
    key="site_depth_value"
)

st.sidebar.info(
    "Orientation convention: +Y is North, +X is East."
)

st.sidebar.header("Urban Elements")

n_buildings = st.sidebar.number_input(
    "Number of buildings",
    min_value=1,
    max_value=50,
    step=1,
    key="n_buildings_value"
)

n_greens = st.sidebar.number_input(
    "Number of green spaces",
    min_value=0,
    max_value=20,
    step=1,
    key="n_greens_value"
)

reset_layout = st.sidebar.button("Reset sample layout")


# ==================================================
# Session state initialization
# ==================================================
if "buildings_df" not in st.session_state or reset_layout:
    st.session_state.buildings_df = generate_default_buildings(
        int(n_buildings),
        site_width,
        site_depth
    )

if "greens_df" not in st.session_state or reset_layout:
    st.session_state.greens_df = generate_default_greens(
        int(n_greens),
        site_width,
        site_depth
    )

default_buildings = generate_default_buildings(
    int(n_buildings),
    site_width,
    site_depth
)

default_greens = generate_default_greens(
    int(n_greens),
    site_width,
    site_depth
)

st.session_state.buildings_df = resize_table(
    st.session_state.buildings_df,
    default_buildings,
    int(n_buildings)
)

st.session_state.greens_df = resize_table(
    st.session_state.greens_df,
    default_greens,
    int(n_greens)
)

# ==================================================
# SECTION 7A - FACADE SENSOR PLACEMENT FUNCTIONS
# ==================================================
def get_facade_name(normal_x, normal_y):
    """Assign a readable façade direction name based on outward normal."""

    if abs(normal_x) >= abs(normal_y):
        if normal_x >= 0:
            return "East-facing façade"
        else:
            return "West-facing façade"
    else:
        if normal_y >= 0:
            return "North-facing façade"
        else:
            return "South-facing façade"


def generate_facade_sensors(
    buildings_df,
    horizontal_spacing=5.0,
    vertical_spacing=3.0
):
    """
    Generate façade sensors for rectangular building masses.

    Sensors are placed:
    - every horizontal_spacing meters along each façade
    - every vertical_spacing meters vertically
    - centered within each spacing interval
    """

    sensor_rows = []
    sensor_id = 1

    for _, building in buildings_df.iterrows():

        building_id = building["building_id"]
        height = float(building["height"])

        if height <= 0:
            continue

        footprint = rectangle_vertices(
            center_x=float(building["center_x"]),
            center_y=float(building["center_y"]),
            length=float(building["length"]),
            width=float(building["width"]),
            rotation_deg=float(building["rotation_deg"])
        )

        for facade_idx in range(4):

            p0 = footprint[facade_idx]
            p1 = footprint[(facade_idx + 1) % 4]

            edge_vector = p1 - p0
            facade_length = float(np.linalg.norm(edge_vector))

            if facade_length <= 0:
                continue

            tangent = edge_vector / facade_length

            # Outward normal for the rectangle vertex order
            outward_normal = np.array([tangent[1], -tangent[0]])

            normal_x = float(outward_normal[0])
            normal_y = float(outward_normal[1])

            facade_name = get_facade_name(normal_x, normal_y)

            s_values = np.arange(
                horizontal_spacing / 2,
                facade_length,
                horizontal_spacing
            )

            if len(s_values) == 0:
                s_values = np.array([facade_length / 2])

            z_values = np.arange(
                vertical_spacing / 2,
                height,
                vertical_spacing
            )

            if len(z_values) == 0:
                z_values = np.array([height / 2])

            for s in s_values:
                for z in z_values:

                    point_xy = p0 + tangent * s

                    distance_left = float(s)
                    distance_right = float(facade_length - s)
                    distance_down = float(z)
                    distance_up = float(height - z)

                    relative_x = (
                        distance_left / (distance_left + distance_right)
                        if (distance_left + distance_right) > 0
                        else 0.5
                    )

                    relative_y = (
                        distance_down / (distance_down + distance_up)
                        if (distance_down + distance_up) > 0
                        else 0.5
                    )

                    sensor_rows.append({
                        "sensor_id": f"S{sensor_id:05d}",
                        "building_id": building_id,
                        "facade_id": f"{building_id}_F{facade_idx + 1}",
                        "facade_name": facade_name,

                        "point_x": round(float(point_xy[0]), 4),
                        "point_y": round(float(point_xy[1]), 4),
                        "point_z": round(float(z), 4),

                        "facade_x": round(normal_x, 4),
                        "facade_y": round(normal_y, 4),

                        "distance_up": round(distance_up, 4),
                        "distance_right": round(distance_right, 4),
                        "distance_down": round(distance_down, 4),
                        "distance_left": round(distance_left, 4),

                        "relative_x": round(relative_x, 4),
                        "relative_y": round(relative_y, 4),

                        # Temporary placeholder.
                        # Later we calculate this by outward ray-casting.
                        "distance_obstacle": 100.0
                    })

                    sensor_id += 1

    return pd.DataFrame(sensor_rows)


def add_sensors_to_figure(fig, sensor_df):
    """
    Add façade sensors as orange 3D points to the existing urban massing figure.
    Points are slightly offset outward from the façade surface for visibility.
    """

    if sensor_df is None or len(sensor_df) == 0:
        return fig

    plot_x = sensor_df["point_x"] + sensor_df["facade_x"] * 0.18
    plot_y = sensor_df["point_y"] + sensor_df["facade_y"] * 0.18
    plot_z = sensor_df["point_z"]

    hover_text = (
        "<b>" + sensor_df["sensor_id"].astype(str) + "</b><br>"
        + "Building: " + sensor_df["building_id"].astype(str) + "<br>"
        + "Façade: " + sensor_df["facade_id"].astype(str) + "<br>"
        + "Direction: " + sensor_df["facade_name"].astype(str) + "<br>"
        + "X: " + sensor_df["point_x"].astype(str) + " m<br>"
        + "Y: " + sensor_df["point_y"].astype(str) + " m<br>"
        + "Z: " + sensor_df["point_z"].astype(str) + " m<br>"
        + "facade_x: " + sensor_df["facade_x"].astype(str) + "<br>"
        + "facade_y: " + sensor_df["facade_y"].astype(str)
    )

    fig.add_trace(go.Scatter3d(
        x=plot_x,
        y=plot_y,
        z=plot_z,
        mode="markers",
        marker=dict(
            size=4,
            color="orange",
            opacity=0.95
        ),
        text=hover_text,
        hovertemplate="%{text}<extra></extra>",
        name="Façade sensors",
        showlegend=True
    ))

    return fig



# ==================================================
# SECTION 8A - OBSTACLE DISTANCE CALCULATION
# ==================================================
def cross_2d(a, b):
    """2D cross product."""
    return a[0] * b[1] - a[1] * b[0]


def ray_segment_intersection_distance(ray_origin, ray_direction, seg_a, seg_b, eps=1e-9):
    """
    Calculate the distance from a ray origin to a 2D segment intersection.

    Ray:
        P(t) = ray_origin + t * ray_direction, t >= 0

    Segment:
        Q(u) = seg_a + u * (seg_b - seg_a), 0 <= u <= 1

    Returns:
        distance t if intersection exists, otherwise None.
    """

    p = np.array(ray_origin, dtype=float)
    d = np.array(ray_direction, dtype=float)

    d_norm = np.linalg.norm(d)
    if d_norm < eps:
        return None

    d = d / d_norm

    q = np.array(seg_a, dtype=float)
    e = np.array(seg_b, dtype=float) - q

    denom = cross_2d(d, e)

    if abs(denom) < eps:
        return None

    q_minus_p = q - p

    t = cross_2d(q_minus_p, e) / denom
    u = cross_2d(q_minus_p, d) / denom

    if t > eps and -eps <= u <= 1 + eps:
        return float(t)

    return None


def calculate_distance_obstacle(
    sensor_df,
    buildings_df,
    max_distance=24.0,
    sentinel_distance=100.0
):
    """
    Calculate outward obstruction distance for each façade sensor.

    For each sensor:
    - Cast a ray from the sensor point in the outward façade normal direction.
    - Check intersection with other building footprints.
    - Only buildings taller than the sensor height are considered obstacles.
    - If nearest hit is within max_distance, assign that distance.
    - Otherwise, assign sentinel_distance.

    This approximates the Grasshopper outward ray-casting logic.
    """

    if sensor_df is None or len(sensor_df) == 0:
        return sensor_df

    result_df = sensor_df.copy()

    building_records = []

    for _, building in buildings_df.iterrows():
        building_id = str(building["building_id"])
        height = float(building["height"])

        footprint = rectangle_vertices(
            center_x=float(building["center_x"]),
            center_y=float(building["center_y"]),
            length=float(building["length"]),
            width=float(building["width"]),
            rotation_deg=float(building["rotation_deg"])
        )

        building_records.append({
            "building_id": building_id,
            "height": height,
            "footprint": footprint
        })

    distance_values = []
    obstacle_ids = []

    for _, sensor in result_df.iterrows():

        sensor_building_id = str(sensor["building_id"])

        origin = np.array([
            float(sensor["point_x"]),
            float(sensor["point_y"])
        ])

        direction = np.array([
            float(sensor["facade_x"]),
            float(sensor["facade_y"])
        ])

        sensor_z = float(sensor["point_z"])

        nearest_distance = None
        nearest_obstacle_id = None

        for building in building_records:

            # Do not test the sensor's own building
            if building["building_id"] == sensor_building_id:
                continue

            # If the sensor is higher than the potential obstacle, ignore it
            if sensor_z > building["height"]:
                continue

            footprint = building["footprint"]

            # Test ray intersection with each footprint edge
            for edge_idx in range(4):
                seg_a = footprint[edge_idx]
                seg_b = footprint[(edge_idx + 1) % 4]

                hit_distance = ray_segment_intersection_distance(
                    ray_origin=origin,
                    ray_direction=direction,
                    seg_a=seg_a,
                    seg_b=seg_b
                )

                if hit_distance is None:
                    continue

                if hit_distance <= max_distance:
                    if nearest_distance is None or hit_distance < nearest_distance:
                        nearest_distance = hit_distance
                        nearest_obstacle_id = building["building_id"]

        if nearest_distance is None:
            distance_values.append(float(sentinel_distance))
            obstacle_ids.append(None)
        else:
            distance_values.append(round(float(nearest_distance), 4))
            obstacle_ids.append(nearest_obstacle_id)

    result_df["distance_obstacle"] = distance_values
    result_df["obstacle_building_id"] = obstacle_ids

    return result_df



# ==================================================
# SECTION 9 - ML PREDICTION AND METRIC VISUALIZATION
# ==================================================


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "visual_comfort_model.joblib"

# UI order: daylight → solar exposure → view to parks
METRIC_UI_ORDER = [
    "vsc",
    "vdf",
    "sa",
    "dsh",
    "peak_irr",
    "vp"
]

METRIC_FULL_NAMES = {
    "vsc": "Vertical Sky Component (%)",
    "vdf": "Vertical Daylight Factor (%)",
    "sa": "Sunlight Autonomy (%)",
    "dsh": "Direct Sun Hours on 21 March (h)",
    "peak_irr": "Peak Irradiance (W/m²)",
    "vp": "Visibility Percent to Parks (%)",
}

METRIC_DOMAINS = {
    "vsc": {
        0: {"label": "< 5%", "color": "red"},
        1: {"label": "5% ≤ VSC < 15%", "color": "orange"},
        2: {"label": "15% ≤ VSC < 27%", "color": "yellow"},
        3: {"label": "≥ 27%", "color": "green"},
    },

    "vdf": {
        0: {"label": "< 8%", "color": "red"},
        1: {"label": "8% ≤ VDF < 12%", "color": "yellow"},
        2: {"label": "≥ 12%", "color": "green"},
    },

    "sa": {
        0: {"label": "< 25%", "color": "red"},
        1: {"label": "25% ≤ SA < 50%", "color": "orange"},
        2: {"label": "50% ≤ SA < 75%", "color": "yellow"},
        3: {"label": "≥ 75%", "color": "green"},
    },

    "dsh": {
        0: {"label": "< 1.5 h", "color": "red"},
        1: {"label": "1.5 h ≤ DSH < 3 h", "color": "orange"},
        2: {"label": "3 h ≤ DSH < 4 h", "color": "yellow"},
        3: {"label": "≥ 4 h", "color": "green"},
    },

    "peak_irr": {
        0: {"label": "≤ 250 W/m²", "color": "green"},
        1: {"label": "> 250 W/m²", "color": "red"},
    },

    "vp": {
        -1: {"label": "No greenspace", "color": "grey"},
        0: {"label": "< 25%", "color": "red"},
        1: {"label": "25% ≤ VP < 50%", "color": "orange"},
        2: {"label": "50% ≤ VP < 75%", "color": "yellow"},
        3: {"label": "≥ 75%", "color": "green"},
    },
}


def format_metric_label(metric_key):
    """Return the full UI label for a metric key."""
    return METRIC_FULL_NAMES.get(metric_key, metric_key)


def get_metric_class_color(metric_key, class_value):
    """Return visualization color for a predicted class."""
    try:
        class_value = int(class_value)
        return METRIC_DOMAINS[metric_key][class_value]["color"]
    except Exception:
        return "grey"


def get_metric_class_label(metric_key, class_value):
    """Return human-readable legend label for a predicted class."""
    try:
        class_value = int(class_value)
        return METRIC_DOMAINS[metric_key][class_value]["label"]
    except Exception:
        return "Unknown"


def show_metric_legend(metric_key):
    """Display a compact horizontal segmented legend for the selected metric."""

    st.markdown("### Map Legend")
    st.caption(METRIC_FULL_NAMES[metric_key])

    domain = METRIC_DOMAINS[metric_key]
    classes = list(domain.keys())

    # VP has a special no-greenspace class.
    if metric_key == "vp" and -1 in classes:
        no_green = domain[-1]
        no_green_html = (
            '<div style="display:flex;align-items:center;margin:6px 0 10px 0;">'
            f'<div style="width:22px;height:22px;background:{no_green["color"]};'
            'border:1px solid #111;margin-right:10px;"></div>'
            '<span><b>Class -1</b>: No greenspace</span>'
            '</div>'
        )
        st.markdown(no_green_html, unsafe_allow_html=True)
        classes = [c for c in classes if c != -1]

    if not classes:
        return

    segment_width = 100 / len(classes)

    # Color bar
    bar_parts = []
    for c in classes:
        color = domain[c]["color"]
        bar_parts.append(
            f'<div style="width:{segment_width}%;height:24px;background:{color};"></div>'
        )

    bar_html = (
        '<div style="width:100%;display:flex;border:1px solid #222;'
        'margin-top:8px;margin-bottom:6px;">'
        + ''.join(bar_parts) +
        '</div>'
    )

    # Labels below bar
    label_parts = []
    for c in classes:
        label = domain[c]["label"]
        label_parts.append(
            f'<div style="width:{segment_width}%;text-align:center;'
            'font-size:12px;line-height:1.2;padding:0 2px;">'
            f'<b>{c}</b><br>{label}</div>'
        )

    labels_html = (
        '<div style="width:100%;display:flex;margin-bottom:10px;">'
        + ''.join(label_parts) +
        '</div>'
    )

    st.markdown(bar_html + labels_html, unsafe_allow_html=True)


@st.cache_resource
def load_visual_comfort_model(model_path):
    """Load the joblib model bundle once."""
    import joblib
    return joblib.load(model_path)


def map_regression_to_class(pred_value, centroid_dict, min_cls, max_cls):
    """Map a regressor output to the nearest class centroid."""

    classes = list(centroid_dict.keys())
    centroid_values = np.array([centroid_dict[c] for c in classes], dtype=float)

    pred_value = float(pred_value)
    nearest_idx = np.argmin(np.abs(centroid_values - pred_value))
    chosen_class = classes[nearest_idx]

    chosen_class = max(min_cls, min(max_cls, chosen_class))
    return int(chosen_class)


def predict_visual_comfort_classes(sensor_df, model_path=MODEL_PATH):
    """
    Predict visual comfort classes for all targets using the saved joblib bundle.

    The bundle is expected to include:
    - models
    - target_cols
    - feature_columns
    - class_bounds
    - centroids
    """

    bundle = load_visual_comfort_model(model_path)

    target_cols = bundle["target_cols"]
    feature_columns = bundle["feature_columns"]
    class_bounds = bundle["class_bounds"]
    centroids = bundle["centroids"]
    models = bundle["models"]

    missing_features = [c for c in feature_columns if c not in sensor_df.columns]

    if missing_features:
        raise ValueError(f"Missing required model features: {missing_features}")

    X = sensor_df[feature_columns].copy()

    prediction_df = pd.DataFrame(index=sensor_df.index)

    for i, target in enumerate(target_cols):
        model = models[i]
        raw_pred = model.predict(X)

        min_cls, max_cls = class_bounds[target]
        centroid_dict = centroids[i]

        class_pred = [
            map_regression_to_class(v, centroid_dict, min_cls, max_cls)
            for v in raw_pred
        ]

        prediction_df[target] = class_pred

    result_df = pd.concat([sensor_df.reset_index(drop=True), prediction_df], axis=1)

    return result_df


def add_metric_sensors_to_figure(fig, prediction_df, metric_key, marker_size=4):
    """
    Add classified sensor points to the 3D model using metric-specific colors.
    """

    if prediction_df is None or len(prediction_df) == 0:
        return fig

    if metric_key not in prediction_df.columns:
        return fig

    plot_x = prediction_df["point_x"] + prediction_df["facade_x"] * 0.18
    plot_y = prediction_df["point_y"] + prediction_df["facade_y"] * 0.18
    plot_z = prediction_df["point_z"]

    class_values = prediction_df[metric_key].astype(int)
    colors = [
        get_metric_class_color(metric_key, v)
        for v in class_values
    ]

    labels = [
        get_metric_class_label(metric_key, v)
        for v in class_values
    ]

    hover_text = (
        "<b>" + prediction_df["sensor_id"].astype(str) + "</b><br>"
        + "Building: " + prediction_df["building_id"].astype(str) + "<br>"
        + "Façade: " + prediction_df["facade_id"].astype(str) + "<br>"
        + "Metric: " + METRIC_FULL_NAMES[metric_key] + "<br>"
        + "Predicted class: " + class_values.astype(str) + "<br>"
        + "Class range: " + pd.Series(labels, index=prediction_df.index).astype(str) + "<br>"
        + "X: " + prediction_df["point_x"].astype(str) + " m<br>"
        + "Y: " + prediction_df["point_y"].astype(str) + " m<br>"
        + "Z: " + prediction_df["point_z"].astype(str) + " m<br>"
        + "distance_obstacle: " + prediction_df["distance_obstacle"].astype(str)
    )

    fig.add_trace(go.Scatter3d(
        x=plot_x,
        y=plot_y,
        z=plot_z,
        mode="markers",
        marker=dict(
            size=marker_size,
            color=colors,
            opacity=0.95
        ),
        text=hover_text,
        hovertemplate="%{text}<extra></extra>",
        name=METRIC_FULL_NAMES[metric_key],
        showlegend=False
    ))

    return fig



# ==================================================
# SECTION 10A - FACADE PATCH VISUALIZATION
# ==================================================
def add_metric_patches_to_figure(
    fig,
    prediction_df,
    metric_key,
    horizontal_spacing=5.0,
    vertical_spacing=3.0
):
    """
    Add colored rectangular façade patches around each sensor.

    Each patch is centered on the sensor point and colored according to
    the predicted class of the selected visual comfort metric.
    """

    if prediction_df is None or len(prediction_df) == 0:
        return fig

    if metric_key not in prediction_df.columns:
        return fig

    grouped_meshes = {}

    for _, row in prediction_df.iterrows():

        class_value = int(row[metric_key])
        color = get_metric_class_color(metric_key, class_value)

        normal = np.array([
            float(row["facade_x"]),
            float(row["facade_y"])
        ])

        normal_norm = np.linalg.norm(normal)

        if normal_norm == 0:
            continue

        normal = normal / normal_norm

        # Tangent direction along façade plane
        tangent = np.array([
            -normal[1],
            normal[0]
        ])

        # Patch dimensions, clipped near façade edges
        # Slightly overlap neighboring patches to reduce visible grid gaps
        half_width = min(
            horizontal_spacing * 0.53,
            max(float(row["distance_left"]), 0.05),
            max(float(row["distance_right"]), 0.05)
        )

        half_height = min(
            vertical_spacing * 0.53,
            max(float(row["distance_down"]), 0.05),
            max(float(row["distance_up"]), 0.05)
        )

        # Slight outward offset so the colored patch is visible
        offset = 0.22

        center_xy = np.array([
            float(row["point_x"]),
            float(row["point_y"])
        ]) + normal * offset

        z_center = float(row["point_z"])

        # Four patch corners
        p1_xy = center_xy - tangent * half_width
        p2_xy = center_xy + tangent * half_width
        p3_xy = center_xy + tangent * half_width
        p4_xy = center_xy - tangent * half_width

        z_bottom = z_center - half_height
        z_top = z_center + half_height

        vertices = [
            [p1_xy[0], p1_xy[1], z_bottom],
            [p2_xy[0], p2_xy[1], z_bottom],
            [p3_xy[0], p3_xy[1], z_top],
            [p4_xy[0], p4_xy[1], z_top],
        ]

        if color not in grouped_meshes:
            grouped_meshes[color] = {
                "x": [],
                "y": [],
                "z": [],
                "i": [],
                "j": [],
                "k": [],
            }

        mesh = grouped_meshes[color]
        base_idx = len(mesh["x"])

        for v in vertices:
            mesh["x"].append(v[0])
            mesh["y"].append(v[1])
            mesh["z"].append(v[2])

        # Two triangles per rectangular patch
        mesh["i"] += [base_idx, base_idx]
        mesh["j"] += [base_idx + 1, base_idx + 2]
        mesh["k"] += [base_idx + 2, base_idx + 3]

    for color, mesh in grouped_meshes.items():
        fig.add_trace(go.Mesh3d(
            x=mesh["x"],
            y=mesh["y"],
            z=mesh["z"],
            i=mesh["i"],
            j=mesh["j"],
            k=mesh["k"],
            color=color,
            opacity=0.92,
            hoverinfo="skip",
            showlegend=False
        ))

    return fig



# ==================================================
# SECTION 10B - GEOMETRIC VP CALCULATION
# ==================================================
def normalize_2d(v, eps=1e-9):
    """Normalize a 2D vector."""
    v = np.array(v, dtype=float)
    n = np.linalg.norm(v)
    if n < eps:
        return None
    return v / n


def rotate_vector_2d(v, angle_deg):
    """Rotate a 2D vector by angle in degrees."""
    theta = np.deg2rad(angle_deg)
    c = np.cos(theta)
    s = np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    return rot @ np.array(v, dtype=float)


def build_building_obstacle_records(buildings_df):
    """Prepare building footprints for 2D ray obstruction tests."""
    records = []

    for _, building in buildings_df.iterrows():
        footprint = rectangle_vertices(
            center_x=float(building["center_x"]),
            center_y=float(building["center_y"]),
            length=float(building["length"]),
            width=float(building["width"]),
            rotation_deg=float(building["rotation_deg"])
        )

        records.append({
            "building_id": str(building["building_id"]),
            "height": float(building["height"]),
            "footprint": footprint
        })

    return records


def build_green_space_records(greens_df):
    """Prepare green-space footprints for 2D ray visibility tests."""
    records = []

    for _, green in greens_df.iterrows():
        if float(green["length"]) <= 0 or float(green["width"]) <= 0:
            continue

        footprint = rectangle_vertices(
            center_x=float(green["center_x"]),
            center_y=float(green["center_y"]),
            length=float(green["length"]),
            width=float(green["width"]),
            rotation_deg=float(green["rotation_deg"])
        )

        records.append({
            "green_id": str(green["green_id"]),
            "footprint": footprint
        })

    return records


def nearest_polygon_ray_hit_distance(ray_origin, ray_direction, footprint, max_distance=100.0):
    """
    Return nearest ray intersection distance with a polygon footprint.
    Returns None if no hit is found within max_distance.
    """

    nearest = None
    n = len(footprint)

    for i in range(n):
        seg_a = footprint[i]
        seg_b = footprint[(i + 1) % n]

        hit = ray_segment_intersection_distance(
            ray_origin=ray_origin,
            ray_direction=ray_direction,
            seg_a=seg_a,
            seg_b=seg_b
        )

        if hit is None:
            continue

        if hit <= max_distance:
            if nearest is None or hit < nearest:
                nearest = hit

    return nearest


def nearest_obstacle_distance_for_ray(
    ray_origin,
    ray_direction,
    sensor_z,
    sensor_building_id,
    building_records,
    max_distance=100.0
):
    """
    Return nearest building obstruction distance along a ray.

    The sensor's own building is ignored.
    Buildings lower than the sensor height are ignored.
    """

    nearest = None

    for building in building_records:

        if building["building_id"] == str(sensor_building_id):
            continue

        if float(sensor_z) > float(building["height"]):
            continue

        hit = nearest_polygon_ray_hit_distance(
            ray_origin=ray_origin,
            ray_direction=ray_direction,
            footprint=building["footprint"],
            max_distance=max_distance
        )

        if hit is None:
            continue

        if nearest is None or hit < nearest:
            nearest = hit

    return nearest


def nearest_green_distance_for_ray(
    ray_origin,
    ray_direction,
    green_records,
    max_distance=100.0
):
    """Return nearest green-space hit distance along a ray."""

    nearest = None

    for green in green_records:

        hit = nearest_polygon_ray_hit_distance(
            ray_origin=ray_origin,
            ray_direction=ray_direction,
            footprint=green["footprint"],
            max_distance=max_distance
        )

        if hit is None:
            continue

        if nearest is None or hit < nearest:
            nearest = hit

    return nearest


def vp_percent_to_class(vp_percent):
    """Convert VP percentage to VP class."""
    if vp_percent < 25:
        return 0
    elif vp_percent < 50:
        return 1
    elif vp_percent < 75:
        return 2
    else:
        return 3


def calculate_geometric_vp_classes(
    sensor_df,
    buildings_df,
    greens_df,
    fov_degrees=90.0,
    n_rays=61,
    max_view_distance=100.0
):
    """
    Calculate VP classes geometrically from sensor-to-green-space visibility.

    If there is no valid green space:
        VP = -1 for all sensors.

    If green space exists:
        VP is calculated from the percentage of unobstructed rays
        in the façade outward view cone that hit green-space footprints.
    """

    if sensor_df is None or len(sensor_df) == 0:
        return []

    green_records = build_green_space_records(greens_df)

    if len(green_records) == 0:
        return [-1 for _ in range(len(sensor_df))]

    building_records = build_building_obstacle_records(buildings_df)

    ray_angles = np.linspace(
        -fov_degrees / 2,
        fov_degrees / 2,
        int(n_rays)
    )

    vp_classes = []
    vp_percents = []

    for _, sensor in sensor_df.iterrows():

        origin = np.array([
            float(sensor["point_x"]),
            float(sensor["point_y"])
        ])

        normal = normalize_2d([
            float(sensor["facade_x"]),
            float(sensor["facade_y"])
        ])

        if normal is None:
            vp_classes.append(0)
            vp_percents.append(0.0)
            continue

        sensor_z = float(sensor["point_z"])
        sensor_building_id = str(sensor["building_id"])

        visible_green_rays = 0
        total_rays = len(ray_angles)

        for angle in ray_angles:

            ray_direction = rotate_vector_2d(normal, angle)
            ray_direction = normalize_2d(ray_direction)

            if ray_direction is None:
                continue

            green_hit = nearest_green_distance_for_ray(
                ray_origin=origin,
                ray_direction=ray_direction,
                green_records=green_records,
                max_distance=max_view_distance
            )

            if green_hit is None:
                continue

            obstacle_hit = nearest_obstacle_distance_for_ray(
                ray_origin=origin,
                ray_direction=ray_direction,
                sensor_z=sensor_z,
                sensor_building_id=sensor_building_id,
                building_records=building_records,
                max_distance=max_view_distance
            )

            # Green is visible if no obstacle exists before the green hit.
            if obstacle_hit is None or obstacle_hit > green_hit:
                visible_green_rays += 1

        vp_percent = 100.0 * visible_green_rays / total_rays
        vp_class = vp_percent_to_class(vp_percent)

        vp_percents.append(round(vp_percent, 2))
        vp_classes.append(vp_class)

    # Store the raw geometric VP percentage as a helper column if possible.
    # The caller can attach this column to prediction_df.
    return vp_classes, vp_percents



# ==================================================
# SECTION GEOMETRY CHECKS
# ==================================================
def get_rect_footprint_from_row(row, element_type="building"):
    """Return rotated rectangle footprint from a building or green-space row."""

    return rectangle_vertices(
        center_x=float(row["center_x"]),
        center_y=float(row["center_y"]),
        length=float(row["length"]),
        width=float(row["width"]),
        rotation_deg=float(row["rotation_deg"])
    )


def footprint_inside_site(footprint, site_width, site_depth, eps=1e-6):
    """Check whether all footprint vertices are inside the site boundary."""

    for x, y in footprint:
        if x < -eps or x > site_width + eps:
            return False
        if y < -eps or y > site_depth + eps:
            return False

    return True


def get_polygon_axes(poly):
    """Return normalized separating axes for a convex polygon."""

    axes = []
    n = len(poly)

    for i in range(n):
        p0 = poly[i]
        p1 = poly[(i + 1) % n]
        edge = p1 - p0

        normal = np.array([-edge[1], edge[0]], dtype=float)
        norm = np.linalg.norm(normal)

        if norm > 1e-9:
            axes.append(normal / norm)

    return axes


def project_polygon(poly, axis):
    """Project polygon vertices onto an axis."""

    dots = poly @ axis
    return float(np.min(dots)), float(np.max(dots))


def polygons_overlap(poly_a, poly_b, eps=1e-6):
    """
    Check overlap between two convex polygons using SAT.

    Touching edges are not treated as problematic overlap.
    """

    axes = get_polygon_axes(poly_a) + get_polygon_axes(poly_b)

    for axis in axes:
        min_a, max_a = project_polygon(poly_a, axis)
        min_b, max_b = project_polygon(poly_b, axis)

        if max_a <= min_b + eps or max_b <= min_a + eps:
            return False

    return True


def run_geometry_checks(site_width, site_depth, buildings_df, greens_df):
    """
    Run geometry validation checks:
    - buildings outside site
    - green spaces outside site
    - building-building overlap
    - green-space / building overlap
    """

    issues = []
    warnings = []

    building_footprints = []
    green_footprints = []

    # -----------------------------
    # Building checks
    # -----------------------------
    for _, row in buildings_df.iterrows():
        b_id = str(row["building_id"])

        if float(row["length"]) <= 0 or float(row["width"]) <= 0 or float(row["height"]) <= 0:
            issues.append(f"Building {b_id} has invalid dimensions.")
            continue

        fp = get_rect_footprint_from_row(row, "building")

        building_footprints.append({
            "id": b_id,
            "footprint": fp,
            "height": float(row["height"])
        })

        if not footprint_inside_site(fp, site_width, site_depth):
            issues.append(f"Building {b_id} extends outside the site boundary.")

    # -----------------------------
    # Green-space checks
    # -----------------------------
    for _, row in greens_df.iterrows():
        g_id = str(row["green_id"])

        if float(row["length"]) <= 0 or float(row["width"]) <= 0:
            issues.append(f"Green space {g_id} has invalid dimensions.")
            continue

        fp = get_rect_footprint_from_row(row, "green")

        green_footprints.append({
            "id": g_id,
            "footprint": fp
        })

        if not footprint_inside_site(fp, site_width, site_depth):
            issues.append(f"Green space {g_id} extends outside the site boundary.")

    # -----------------------------
    # Building-building overlap
    # -----------------------------
    for i in range(len(building_footprints)):
        for j in range(i + 1, len(building_footprints)):
            b1 = building_footprints[i]
            b2 = building_footprints[j]

            if polygons_overlap(b1["footprint"], b2["footprint"]):
                issues.append(f"Buildings {b1['id']} and {b2['id']} overlap.")

    # -----------------------------
    # Green-space / building overlap
    # -----------------------------
    for green in green_footprints:
        for building in building_footprints:
            if polygons_overlap(green["footprint"], building["footprint"]):
                warnings.append(
                    f"Green space {green['id']} overlaps with building {building['id']}."
                )

    return issues, warnings


def show_geometry_checks(site_width, site_depth, buildings_df, greens_df):
    """Display geometry validation result in the app."""

    issues, warnings = run_geometry_checks(
        site_width=site_width,
        site_depth=site_depth,
        buildings_df=buildings_df,
        greens_df=greens_df
    )

    with st.expander("Geometry Checks", expanded=False):
        if not issues and not warnings:
            st.success("Geometry looks valid.")

        if issues:
            st.error("Critical geometry issues detected:")
            for issue in issues:
                st.write(f"• {issue}")

        if warnings:
            st.warning("Geometry warnings:")
            for warning in warnings:
                st.write(f"• {warning}")

        st.caption(
            "Checks include site boundary containment, building overlap, "
            "and green-space overlap with buildings."
        )


# ==================================================
# Main layout - Single unified 3D model
# ==================================================
left_col, right_col = st.columns([1.15, 1.85])

with left_col:
    st.subheader("Geometry Inputs")

    building_tab, green_tab = st.tabs(["Buildings", "Green Spaces"])

    with building_tab:
        st.caption("Define building location, size, height, and rotation.")

        edited_buildings = st.data_editor(
            st.session_state.buildings_df,
            use_container_width=True,
            hide_index=True,
            num_rows="fixed",
            key="building_editor",
            column_config={
                "building_id": st.column_config.TextColumn("Building ID"),
                "center_x": st.column_config.NumberColumn("Center X", step=1.0),
                "center_y": st.column_config.NumberColumn("Center Y", step=1.0),
                "length": st.column_config.NumberColumn("Length", min_value=0.1, step=1.0),
                "width": st.column_config.NumberColumn("Width", min_value=0.1, step=1.0),
                "height": st.column_config.NumberColumn("Height", min_value=0.1, step=1.0),
                "rotation_deg": st.column_config.NumberColumn("Rotation °", step=5.0),
            }
        )

    with green_tab:
        st.caption("Define green-space location, size, and rotation.")

        edited_greens = st.data_editor(
            st.session_state.greens_df,
            use_container_width=True,
            hide_index=True,
            num_rows="fixed",
            key="green_editor",
            column_config={
                "green_id": st.column_config.TextColumn("Green ID"),
                "center_x": st.column_config.NumberColumn("Center X", step=1.0),
                "center_y": st.column_config.NumberColumn("Center Y", step=1.0),
                "length": st.column_config.NumberColumn("Length", min_value=0.1, step=1.0),
                "width": st.column_config.NumberColumn("Width", min_value=0.1, step=1.0),
                "rotation_deg": st.column_config.NumberColumn("Rotation °", step=5.0),
            }
        )

    st.session_state.buildings_df = edited_buildings
    st.session_state.greens_df = edited_greens

    # -----------------------------
    # Save current layout
    # -----------------------------
    current_layout = {
        "site_width": float(site_width),
        "site_depth": float(site_depth),
        "buildings": edited_buildings.to_dict(orient="records"),
        "green_spaces": edited_greens.to_dict(orient="records"),
    }

    st.download_button(
        label="Save layout as JSON",
        data=json.dumps(current_layout, indent=2).encode("utf-8"),
        file_name="urban_visual_comfort_layout.json",
        mime="application/json",
        key="download_current_layout_json"
    )

    # -----------------------------
    # Geometry validation
    # -----------------------------
    show_geometry_checks(site_width, site_depth, edited_buildings, edited_greens)

    # -----------------------------
    # Sensor settings
    # -----------------------------
    with st.expander("Sensor Grid Settings", expanded=True):
        horizontal_spacing = st.number_input(
        "Horizontal sensor spacing (m)",
        min_value=1.0,
        max_value=20.0,
        value=5.0,
        step=0.5,
        key="sensor_horizontal_spacing"
    )

        vertical_spacing = st.number_input(
            "Vertical sensor spacing (m)",
            min_value=1.0,
            max_value=10.0,
            value=3.0,
            step=0.5,
            key="sensor_vertical_spacing"
        )

        if "calculate_distance_obstacle" in globals():
            max_obstacle_distance = st.number_input(
                "Obstruction search distance (m)",
                min_value=1.0,
                max_value=100.0,
                value=24.0,
                step=1.0,
                key="max_obstacle_distance"
            )
        else:
            max_obstacle_distance = 24.0

    with st.expander("Map Display Settings", expanded=True):
        show_sensors = st.checkbox(
            "Show sensor/grid overlay",
            value=True,
            key="show_facade_sensors"
        )

        sensor_marker_size = st.slider(
            "Sensor point size",
            min_value=2,
            max_value=8,
            value=4,
            step=1,
            key="sensor_marker_size"
        )

        visualization_style = st.radio(
            "Map display style",
            ["Façade heatmap patches", "Sensor points"],
            index=0,
            key="visualization_style"
        )

        show_3d_axes = st.checkbox(
            "Show 3D axes/grid",
            value=False,
            key="show_3d_axes"
        )

    raw_sensor_df = generate_facade_sensors(
        edited_buildings,
        horizontal_spacing=horizontal_spacing,
        vertical_spacing=vertical_spacing
    )

    if "calculate_distance_obstacle" in globals():
        sensor_df = calculate_distance_obstacle(
            raw_sensor_df,
            edited_buildings,
            max_distance=max_obstacle_distance,
            sentinel_distance=100.0
        )
    else:
        sensor_df = raw_sensor_df

    st.session_state.sensor_df = sensor_df

    # -----------------------------
    # ML prediction settings
    # -----------------------------
    st.markdown("### Visual Comfort Map")

    selected_metric = st.selectbox(
        "Output metric",
        METRIC_UI_ORDER,
        format_func=format_metric_label,
        key="selected_visual_comfort_metric"
    )

    # VP geometry controls are only relevant for Visibility Percent to Parks.
    if selected_metric == "vp":
        with st.expander("Advanced VP geometry settings", expanded=False):
            st.caption(
                "These settings control the ray-casting field of view used to calculate "
                "Visibility Percent to Parks from the green-space geometry."
            )

            vp_fov_degrees = st.slider(
                "VP field of view angle (degrees)",
                min_value=45,
                max_value=120,
                value=100,
                step=5,
                key="vp_fov_degrees"
            )

            vp_n_rays = st.select_slider(
                "VP ray count",
                options=[61, 81, 101, 121, 151],
                value=121,
                key="vp_n_rays"
            )

            vp_max_view_distance = st.number_input(
                "VP maximum view distance (m)",
                min_value=10.0,
                max_value=300.0,
                value=100.0,
                step=10.0,
                key="vp_max_view_distance"
            )
    else:
        # Defaults used internally when the selected metric is not VP.
        vp_fov_degrees = 100
        vp_n_rays = 121
        vp_max_view_distance = 100.0

    if "run_ml_prediction_state" not in st.session_state:
        st.session_state.run_ml_prediction_state = True

    if st.button(
        "Analysis: ON" if st.session_state.run_ml_prediction_state else "Analysis: OFF",
        key="run_ml_prediction_toggle_button",
        use_container_width=True
    ):
        st.session_state.run_ml_prediction_state = not st.session_state.run_ml_prediction_state
        st.rerun()

    run_prediction = st.session_state.run_ml_prediction_state

    if run_prediction:
        st.success("Analysis is active.")
    else:
        st.warning("Analysis is paused.")

    model_file_exists = Path(MODEL_PATH).exists()

    prediction_df = None

    if not model_file_exists:
        st.error(f"Model file not found: {MODEL_PATH}")

    elif run_prediction and len(sensor_df) > 0:
        try:
            prediction_df = predict_visual_comfort_classes(sensor_df, MODEL_PATH)

            # Geometric VP override:
            # VP depends directly on the actual green-space geometry.
            # Therefore, VP is recalculated by ray-casting to green spaces,
            # instead of relying only on the ML model output.
            valid_green_spaces = edited_greens[
                (edited_greens["length"] > 0) &
                (edited_greens["width"] > 0)
            ]

            has_valid_green_space = len(valid_green_spaces) > 0
            st.session_state.has_valid_green_space = has_valid_green_space

            if "vp" in prediction_df.columns:
                vp_result = calculate_geometric_vp_classes(
                    sensor_df=prediction_df,
                    buildings_df=edited_buildings,
                    greens_df=valid_green_spaces,
                    fov_degrees=vp_fov_degrees,
                    n_rays=vp_n_rays,
                    max_view_distance=vp_max_view_distance
                )

                if isinstance(vp_result, tuple):
                    vp_classes, vp_percents = vp_result
                    prediction_df["vp"] = vp_classes
                    prediction_df["vp_percent_geom"] = vp_percents
                else:
                    prediction_df["vp"] = vp_result
                    prediction_df["vp_percent_geom"] = -1

            st.session_state.prediction_df = prediction_df
            st.success("Prediction updated.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            prediction_df = None

    # -----------------------------
    # Legend
    # -----------------------------
    if run_prediction and prediction_df is not None:
        show_metric_legend(selected_metric)

        if selected_metric in prediction_df.columns:
            with st.expander("Class distribution", expanded=False):
                class_counts = (
                    prediction_df[selected_metric]
                    .value_counts()
                    .sort_index()
                    .rename_axis("Class")
                    .reset_index(name="Sensor count")
                )

                class_counts["Percentage (%)"] = (
                    class_counts["Sensor count"] / len(prediction_df) * 100
                ).round(1)

                st.dataframe(
                    class_counts,
                    hide_index=True,
                    use_container_width=True
                )

    # -----------------------------
    # Compact summary and exports
    # -----------------------------
    with st.expander("Summary & Export", expanded=False):
        summary_cols = st.columns(3)

        summary_cols[0].metric("Site", f"{site_width:.0f} × {site_depth:.0f} m")
        summary_cols[1].metric("Buildings", len(edited_buildings))
        summary_cols[2].metric("Green spaces", len(edited_greens))

        summary_cols_2 = st.columns(3)

        summary_cols_2[0].metric("Sensors", len(sensor_df))

        if len(sensor_df) > 0:
            summary_cols_2[1].metric("Façades", sensor_df["facade_id"].nunique())

            if "distance_obstacle" in sensor_df.columns:
                obstructed_count = int((sensor_df["distance_obstacle"] != 100.0).sum())
                summary_cols_2[2].metric("Obstructed sensors", obstructed_count)
            else:
                summary_cols_2[2].metric("Obstructed sensors", "—")
        else:
            summary_cols_2[1].metric("Façades", "—")
            summary_cols_2[2].metric("Obstructed sensors", "—")

        st.markdown("### Downloads")

        download_cols = st.columns(2)

        with download_cols[0]:
            if len(sensor_df) > 0:
                st.download_button(
                    label="Download sensor features",
                    data=sensor_df.to_csv(index=False).encode("utf-8"),
                    file_name="facade_sensor_features.csv",
                    mime="text/csv",
                    key="download_sensor_features"
                )

        with download_cols[1]:
            if prediction_df is not None:
                st.download_button(
                    label="Download prediction results",
                    data=prediction_df.to_csv(index=False).encode("utf-8"),
                    file_name="visual_comfort_predictions.csv",
                    mime="text/csv",
                    key="download_prediction_results"
                )
            else:
                st.info("Prediction CSV becomes available after running the model.")


with right_col:
    st.subheader("3D Visual Comfort Map")

    invalid_buildings = edited_buildings[
        (edited_buildings["length"] <= 0) |
        (edited_buildings["width"] <= 0) |
        (edited_buildings["height"] <= 0)
    ]

    invalid_greens = edited_greens[
        (edited_greens["length"] <= 0) |
        (edited_greens["width"] <= 0)
    ]

    if len(invalid_buildings) > 0:
        st.error(
            "Some buildings have invalid dimensions. "
            "Length, width, and height must be positive."
        )

    elif len(invalid_greens) > 0:
        st.error(
            "Some green spaces have invalid dimensions. "
            "Length and width must be positive."
        )

    else:
        unified_fig = make_3d_figure(
            site_width=site_width,
            site_depth=site_depth,
            buildings_df=edited_buildings,
            greens_df=edited_greens
        )

        if show_sensors and len(sensor_df) > 0:
            if run_prediction and prediction_df is not None:
                if visualization_style == "Façade heatmap patches":
                    unified_fig = add_metric_patches_to_figure(
                        unified_fig,
                        prediction_df,
                        selected_metric,
                        horizontal_spacing=horizontal_spacing,
                        vertical_spacing=vertical_spacing
                    )
                else:
                    unified_fig = add_metric_sensors_to_figure(
                        unified_fig,
                        prediction_df,
                        selected_metric,
                        marker_size=sensor_marker_size
                    )
            else:
                unified_fig = add_sensors_to_figure(unified_fig, sensor_df)
                unified_fig.data[-1].marker.size = sensor_marker_size

        # 3D viewer final display settings
        unified_fig.update_layout(
            height=780,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            scene_camera=dict(
                eye=dict(x=1.45, y=-1.65, z=1.15)
            )
        )

        if not show_3d_axes:
            unified_fig.update_scenes(
                xaxis_visible=False,
                yaxis_visible=False,
                zaxis_visible=False
            )
        else:
            unified_fig.update_scenes(
                xaxis_title="X / East-West (m)",
                yaxis_title="Y / North-South (m)",
                zaxis_title="Height (m)"
            )

        st.plotly_chart(
            unified_fig,
            use_container_width=True,
            key="unified_3d_model"
        )

    with st.expander("Generated Sensor Feature Table", expanded=False):
        if len(sensor_df) > 0:
            st.dataframe(sensor_df, use_container_width=True)
        else:
            st.info("Sensor table will appear here after sensors are generated.")

    with st.expander("Prediction Result Table", expanded=False):
        if prediction_df is not None:
            st.dataframe(prediction_df, use_container_width=True)
        else:
            st.info("Prediction results will appear here after running the ML model.")


