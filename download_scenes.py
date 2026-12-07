
import argparse
import os
import subprocess
from huggingface_hub import HfApi, snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=60,
                help="Total number of scenes to have downloaded")
ap.add_argument("--out", default="data")
a = ap.parse_args()

repo = "spatialverse/InteriorGS"
os.makedirs(a.out, exist_ok=True)

# Get available scenes from HuggingFace
files = HfApi().list_repo_files(repo, repo_type="dataset")
scenes = sorted({
    f.split("/")[0]
    for f in files
    if f.count("/") >= 1 and f.split("/")[0][:4].isdigit()
})

# Detect already downloaded scenes
existing = sorted([
    s for s in os.listdir(a.out)
    if os.path.isdir(os.path.join(a.out, s))
    and s[:4].isdigit()
    and os.path.exists(os.path.join(a.out, s, "scene.ply"))
])

existing_set = set(existing)

# Only download missing scenes, until total reaches N
remaining = [s for s in scenes if s not in existing_set]
needed = max(0, a.n - len(existing))

print(f"Already downloaded: {len(existing)}")
print(f"Target total: {a.n}")
print(f"New scenes to download: {min(needed, len(remaining))}")

if needed == 0:
    print("Target already reached. Nothing to download.")
    exit()

for s in remaining[:needed]:
    print(f"\nDownloading scene {len(existing) + 1}/{a.n}: {s}")

    snapshot_download(
        repo,
        repo_type="dataset",
        local_dir=a.out,
        allow_patterns=[
            f"{s}/3dgs_compressed.ply",
            f"{s}/structure.json",
            f"{s}/labels.json"
        ]
    )

    src = f"{a.out}/{s}/3dgs_compressed.ply"
    dst = f"{a.out}/{s}/scene.ply"

    if not os.path.exists(dst):
        subprocess.run(
            ["npx", "-y", "@playcanvas/splat-transform", src, dst],
            check=True
        )

    print(f"Completed: {s}")

print(f"\nDone! Total downloaded scenes: {len(existing) + min(needed, len(remaining))}")
