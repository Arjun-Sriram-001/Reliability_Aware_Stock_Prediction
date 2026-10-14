"""Write a content manifest for the archived raw OHLCV files."""
from pathlib import Path

from src.data_validation import write_manifest


ROOT = Path(__file__).resolve().parents[1]
raw_files = sorted((ROOT / "data" / "raw").glob("*.csv"))
if not raw_files:
    raise SystemExit("No raw OHLCV files found under data/raw")
relative_files = [path.relative_to(ROOT) for path in raw_files]
manifest = write_manifest(
    relative_files,
    ROOT / "data_manifest.json",
    source="yfinance (source identified by the original project documentation)",
    pulled_at_utc=None,
)
print(f"Wrote {len(manifest['files'])} data-file hashes to data_manifest.json; source pull time is unknown")
