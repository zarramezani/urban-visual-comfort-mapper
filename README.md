# Urban Visual Comfort Mapper

A Streamlit-based prototype for rapid facade-level visual comfort mapping in urban massing scenarios.

## Main features

- Editable site, building, and green-space inputs
- Interactive 3D urban massing viewer
- North orientation marker
- Automated facade sensor placement
- Obstruction-distance calculation
- Machine-learning prediction using a trained joblib model
- Visual comfort heatmap visualization on building facades
- Metric-specific legends and class distributions
- Save/load urban layout as JSON
- Export sensor features and prediction results

## Visual comfort outputs

1. Vertical Sky Component (%)
2. Vertical Daylight Factor (%)
3. Sunlight Autonomy (%)
4. Direct Sun Hours on 21 March (h)
5. Peak Irradiance (W/m²)
6. Visibility Percent to Parks (%)

## Project structure

visual-comfort-app/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── model/
    └── visual_comfort_model.joblib

## Local run

streamlit run app.py

Alternative command:

python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501

## Model path

The trained machine-learning model should be placed at:

model/visual_comfort_model.joblib

## Coordinate convention

- +X = East
- +Y = North
- +Z = Height
