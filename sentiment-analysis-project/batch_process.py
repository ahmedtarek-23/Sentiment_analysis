import pandas as pd
from preprocess import prepare_dataset

# ─────────────────────────────────────────────────────────────────────────────
# batch_process.py
#
# PURPOSE: Generate the CSV file that the dashboard uses for its charts.
#          The raw data (Twitter + Reddit) already has labels, so we just load,
#          combine, and save — no need to run the slow transformer model here.
#
# HOW TO RUN: python batch_process.py   (run this ONCE before launching app.py)
# ─────────────────────────────────────────────────────────────────────────────

# Step 1 ── Load and combine both raw datasets using the existing pipeline.
#           prepare_dataset() handles column renaming, label mapping, and text
#           cleaning for us. See preprocess.py for the full details.
print("Loading data... (this may take a moment for 230K rows)")
df = prepare_dataset("data/Twitter_Data.csv", "data/Reddit_Data.csv")

# Step 2 ── We only keep the columns the dashboard actually needs:
#             text            → the original comment/tweet text
#             sentiment_label → "Positive", "Neutral", or "Negative"
output_df = df[["text", "sentiment_label"]].dropna()

# Step 3 ── Save to CSV so the dashboard can load it instantly at startup.
output_path = "data/final_dashboard_data.csv"
output_df.to_csv(output_path, index=False)

# Step 4 ── Print a quick summary so you can verify it worked correctly.
print(f"\nDone! Saved {len(output_df):,} rows to '{output_path}'")
print("\nSentiment breakdown:")
print(output_df["sentiment_label"].value_counts().to_string())
