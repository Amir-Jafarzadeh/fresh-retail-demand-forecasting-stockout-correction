"""I put all the paths and constants here in order to change them in one place only."""
from pathlib import Path

# I built every path from the project folder, because then it runs from any location.
ROOT = Path(__file__).resolve().parents[1]
# These are the two original dataset files. I set the paths by hand, so change them if the files move.
SOURCE_TRAIN = Path("/mnt/project-files/train.parquet")
SOURCE_EVAL = Path("/mnt/project-files/eval.parquet")

PROCESSED = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
# I created the folders here because the other scripts expect them to exist.
for p in (PROCESSED, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

# One store + one product = one series.
KEYS = ["store_id", "product_id"]
# I fixed the seed in order to get the same random choices every time I run it.
SEED = 42
# I forecast 7 days ahead because the eval file is exactly one week.
HORIZON = 7
TRAIN_END = "2024-06-25"     # last day of my history
VAL_ORIGIN = "2024-06-18"    # I forecast 06-19..06-25 from here in order to choose the model
TEST_ORIGIN = "2024-06-25"   # I forecast 06-26..07-02 (eval week) from here in order to confirm it
# I put both weeks in one place because every step has to use the same start days.
FOLDS = {"val": VAL_ORIGIN, "test": TEST_ORIGIN}
WARMUP = 28                  # my first forecast starts after 28 days, so no forecast starts inside these days
OPEN_HOURS = slice(6, 22)    # trading hours 06:00-22:00, because stock_hour6_22_cnt uses the same hours
