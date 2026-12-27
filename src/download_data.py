from pathlib import Path
from google.cloud import storage

OUT_DIR = Path("data")
OUT_DIR.mkdir(exist_ok=True)

client = storage.Client.create_anonymous_client()
bucket = client.bucket("dm_graphcast")

targets = [
    ("graphcast/params/", "GraphCast_small"),
    ("graphcast/stats/", ".nc"),
    ("graphcast/dataset/", "res-1.0_levels-13_steps-40"),
]

for prefix, match in targets:
    for blob in bucket.list_blobs(prefix=prefix):
        if match in blob.name:
            dest = OUT_DIR / Path(blob.name).name
            if dest.exists():
                print(f"Skipping (exists): {dest.name}")
                continue
            print(f"Downloading: {blob.name} -> {dest}")
            blob.download_to_filename(dest)

print("\nDone. Files in data/:")
for f in sorted(OUT_DIR.iterdir()):
    print(f"  {f.name} ({f.stat().st_size / 1e6:.1f} MB)")
