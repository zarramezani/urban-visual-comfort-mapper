# Urban Visual Comfort Mapper

*An AI-Powered Tool for Façade-Level Visual Comfort Assessment*

**[Open the interactive mapper](https://zarramezani.github.io/urban-visual-comfort-mapper/)**

The current web edition runs directly in your browser. Use it to compare urban layouts and explore how access to daylight, direct sun and views of parks varies across building façades. No Python installation or account is required.

## Try a layout

1. Open **Examples** and select **Garden courtyard**, start with **New**, or open a saved JSON layout.
2. Edit the site, buildings, green spaces and sensor grid. Dimensions are in metres. The southwest corner is the origin. X points east, Y north and Z up.
3. Select **Run analysis**. Editing the layout clears the previous results until you run again.
4. Choose a metric and rotate the heatmap, or use **All façades** to see every wall. Select a sensor for details.
5. Filter **Sensor results** and choose **Download CSV** for all matching rows. Use **Save** for the editable layout.

The moon and sun button switches between dark and light themes. The map legend shows the share of all site sensors in each class, independent of table filters.

## Reading the results

| Metric | Output |
| --- | --- |
| Vertical sky component (VSC) | Predicted class, percentage interval |
| Vertical daylight factor (VDF) | Predicted class, percentage interval |
| Sunlight autonomy (SA) | Predicted class, percentage interval |
| Direct sun hours on 21 March (DHS) | Predicted class, hours interval |
| Peak irradiance (Peak-Irr) | Predicted class, W/m² interval |
| Park visibility (VP) | Visible percentage of nine ground targets per park |

The browser evaluates five trained LightGBM models. Raw scores represent class estimates. Use the displayed intervals for interpretation. VP counts targets in front of each façade that are visible past surrounding buildings. Gray indicates there is no park to evaluate.

Use **Guide** for sensor placement, obstruction distances and modelling assumptions. Validate the feature conventions against reference layouts before using predictions in research.

## Repository layout

- **Current web edition** — GitHub Pages serves [docs/index.html](docs/index.html). This self-contained file includes the prediction trees and can also be downloaded and opened offline in a modern browser. Project inputs stay in the browser.
- **Legacy Streamlit prototype** — The original Python app, dependencies and model files remain here for research history. The prototype is currently out of service. GitHub Pages runs independently of that code.
