from pathlib import Path

import geopandas
import matplotlib.pyplot as plt

from src_results.constants import US_STATES_GEOJSON_URL
from src_results.metrics_io import load_metrics_data


def create_state_map(task: str, model: str, metric_name: str, output_filename: str | Path):
    """
    Generates and saves a choropleth map of US states for a given metric.
    """
    metrics_df = load_metrics_data(task, model, metric_name)
    if metrics_df.empty:
        print("Cannot generate map: No data loaded.")
        return

    try:
        gdf = geopandas.read_file(US_STATES_GEOJSON_URL)
    except Exception as e:
        print(f"Error loading GeoJSON file: {e}")
        print("Please check your internet connection or the GeoJSON URL.")
        return

    lower_48_gdf = gdf[~gdf["name"].isin(["Alaska", "Hawaii", "Puerto Rico"])]
    merged_gdf = lower_48_gdf.merge(metrics_df, left_on="id", right_on="state_abbr", how="left")

    states_with_data = merged_gdf.dropna(subset=["metric_value"])
    states_without_data = merged_gdf[merged_gdf["metric_value"].isna()]

    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    plt.style.use("default")

    states_without_data.plot(ax=ax, color="#cccccc", edgecolor="white", linewidth=0.5)

    if not states_with_data.empty:
        states_with_data.plot(
            column="metric_value",
            ax=ax,
            edgecolor="white",
            linewidth=0.5,
            cmap="OrRd",
            legend=True,
            legend_kwds={
                "label": f"{metric_name.upper()} Value",
                "orientation": "horizontal",
                "shrink": 0.6,
                "pad": 0.01,
            },
        )
    else:
        print("Warning: Data was loaded but did not match any states in the map.")

    for _, row in states_with_data.iterrows():
        point = row.geometry.representative_point()
        plt.annotate(
            text=f"{row.metric_value:.2f}",
            xy=(point.x, point.y),
            ha="center",
            va="center",
            fontsize=12,
            color="black",
        )

    ax.set_axis_off()
    ax.set_title(
        f"{metric_name.upper()} for {model} Model\nTask: {task}",
        fontsize=16,
        fontweight="bold",
        pad=10,
    )

    plt.savefig(output_filename, dpi=300, bbox_inches="tight")
    print(f"\nSuccessfully created and saved map to: {output_filename}")
    plt.show()

