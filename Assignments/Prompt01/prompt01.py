import sqlite3
import pandas as pd
import matplotlib.pyplot as plt

# Database location
DB_PATH = "../../Data/TM.sqlite"

# Change YOURNETID to your actual NetID
OUTPUT_PDF = "rm5211_prompt01.pdf"

# Pitcher and year
PITCHER = "Flora, Jackson"
YEAR = "2026"

# College strike zone from the course slide.
# Measurements in the database are in feet.
ZONE_SIDE_MIN = -9.95 / 12
ZONE_SIDE_MAX = 9.95 / 12
ZONE_HEIGHT_MIN = 17.75 / 12
ZONE_HEIGHT_MAX = 42.25 / 12
# Connect to TM.sqlite
conn = sqlite3.connect(DB_PATH)

# Get Jackson Flora's 2026 D1 pitches
query = """
SELECT
    TaggedPitchType,
    AutoPitchType,
    PlateLocSide,
    PlateLocHeight
FROM pitches
WHERE Pitcher = ?
  AND Date LIKE ?
  AND Level = 'D1'
  AND TaggedPitchType IS NOT NULL
"""

df = pd.read_sql_query(
    query,
    conn,
    params=(PITCHER, YEAR + "%")
)

conn.close()

# TrackMan tagging is inconsistent for four-seam fastballs, sometimes
# labeled "Fastball" and sometimes "FourSeamFastBall". Merge them.
# The 4 pitches tagged "Other" all have four-seam velocity/spin/break
# profiles (and TrackMan's AutoPitchType agrees), so fold them in too.
df["TaggedPitchType"] = df["TaggedPitchType"].replace(
    {"FourSeamFastBall": "Fastball", "Other": "Fastball"}
)

# "Undefined" means the pitch was never manually tagged (largely one
# untagged outing). Fall back to TrackMan's automatic classification for
# just these pitches, normalizing "Four-Seam" to match "Fastball" above.
# The lone "Splitter" reading has velo/spin/break entirely inside this
# pitcher's ChangeUp range, so it's folded in as a ChangeUp instead of
# standing alone as a category of one.
undefined_mask = df["TaggedPitchType"] == "Undefined"
df.loc[undefined_mask, "TaggedPitchType"] = (
    df.loc[undefined_mask, "AutoPitchType"]
      .replace({"Four-Seam": "Fastball", "Splitter": "ChangeUp"})
)

# Determine whether each pitch is in the strike zone.
# The pitch center must be inside both boundaries.
df["InZone"] = (
    df["PlateLocSide"].between(ZONE_SIDE_MIN, ZONE_SIDE_MAX)
    & df["PlateLocHeight"].between(
        ZONE_HEIGHT_MIN,
        ZONE_HEIGHT_MAX
    )
)
# Calculate zone percentage for each pitch type
results = (
    df.groupby("TaggedPitchType")
      .agg(
          Total_Pitches=("InZone", "size"),
          Pitches_In_Zone=("InZone", "sum")
      )
      .reset_index()
)

results["Zone_Percentage"] = (
    results["Pitches_In_Zone"]
    / results["Total_Pitches"]
    * 100
)

# Put the most frequently thrown pitch types first
results = results.sort_values(
    "Total_Pitches",
    ascending=False
)

# Print the results
print(f"Pitcher: {PITCHER}")
print(f"Year: {YEAR}")
print(f"Total D1 pitches: {len(df)}")
print()
print(results.to_string(index=False))

# Prepare the table for the PDF
display_table = results.copy()

display_table["Zone Percentage"] = (
    display_table["Zone_Percentage"]
    .map(lambda x: f"{x:.1f}%")
)

display_table = display_table[
    [
        "TaggedPitchType",
        "Total_Pitches",
        "Pitches_In_Zone",
        "Zone Percentage"
    ]
]

display_table.columns = [
    "Pitch Type",
    "Total Pitches",
    "Pitches in Zone",
    "Zone %"
]

# Create the PDF
fig, ax = plt.subplots(figsize=(8.5, 6))
ax.axis("off")

table = ax.table(
    cellText=display_table.values,
    colLabels=display_table.columns,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 1.8)

ax.set_title(
    "Jackson Flora — 2026 D1 Zone Percentage by Pitch Type",
    fontsize=14,
    fontweight="bold",
    pad=20
)

ax.text(
    0.5,
    -0.08,
    'College zone: 19.9" wide × 24.5" high; '
    '17.75"–42.25" off the ground.',
    ha="center",
    transform=ax.transAxes,
    fontsize=9
)

plt.savefig(
    OUTPUT_PDF,
    format="pdf",
    bbox_inches="tight"
)

plt.close()

print()
print(f"PDF created: {OUTPUT_PDF}")