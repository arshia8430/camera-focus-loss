"""Extract numerical benchmark artifacts embedded in a saved Kaggle runner notebook."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


MIME = "application/vnd.camera-focus.results+json"


def extract_results(notebook: Path, destination: Path) -> int:
    data = json.loads(notebook.read_text(encoding="utf-8"))
    payloads = [output["data"][MIME] for cell in data["cells"]
                for output in cell.get("outputs", []) if MIME in output.get("data", {})]
    if not payloads:
        raise ValueError("No numerical archive found. Run the benchmark or archive cell and save the notebook.")
    # A running notebook may contain a newer periodic snapshot in an earlier
    # cell than an archive from an older execution in the final cell.
    timestamped = [payload for payload in payloads if payload.get("created_at")]
    payload = max(timestamped, key=lambda value: value["created_at"]) if timestamped else payloads[-1]
    if payload.get("version") != 1:
        raise ValueError("Unsupported archive version")
    raw = base64.b64decode(payload["archive"], validate=True)
    if hashlib.sha256(raw).hexdigest() != payload["sha256"]:
        raise ValueError("Saved numerical archive failed its checksum")
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    with ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        for member in members:
            path = PurePosixPath(member.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in member.filename
                    or path.suffix not in {".csv", ".json", ".yaml", ".txt"}):
                raise ValueError(f"Unexpected archive entry: {member.filename}")
        if archive.testzip() is not None:
            raise ValueError("Numerical archive failed its CRC check")
        destination.mkdir(parents=True)
        archive.extractall(destination)
    return len(members)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    count = extract_results(args.notebook, args.destination)
    print(f"Extracted {count} files to {args.destination}")


if __name__ == "__main__":
    main()
