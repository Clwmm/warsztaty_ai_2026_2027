"""Plot palette and notebook display settings shared by all notebooks."""
import matplotlib.colors as mcolors
import pandas as pd
import seaborn as sns

# Validated reference palette: blue / orange categorical, gray for context, single-hue blue sequential ramp.
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#898781"
BLUE_LIGHT = "#b7d3f6"  # fills behind dark marks (box plots)
TEXT = "#52514e"  # annotations
SEQ = mcolors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def set_style() -> None:
    """Apply the seaborn theme and pandas display options."""
    pd.set_option("display.max_colwidth", 120)
    pd.set_option("display.width", 160)
    sns.set_theme(style="whitegrid", rc={
        "axes.edgecolor": "#c3c2b7", "grid.color": "#e6e5e0", "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
