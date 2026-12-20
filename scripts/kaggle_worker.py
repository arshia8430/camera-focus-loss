"""Run the benchmark independently of Jupyter and archive numerical progress."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from eval_framework.checkpoint import atomic_write


def numerical_archive(run_dir):
    return run_dir.parent / f"{run_dir.name}-latest-numerical.zip"


def snapshot_numerical(run_dir):
    archive = numerical_archive(run_dir)

    def write(stream):
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as zipped:
            for path in sorted(run_dir.rglob("*")):
                relative = path.relative_to(run_dir)
                if path.suffix not in {".csv", ".json", ".yaml", ".txt"} or "cache" in relative.parts:
                    continue
                try:
                    before = path.stat()
                    contents = path.read_bytes()
                    after = path.stat()
                except FileNotFoundError:
                    continue
                if (before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns):
                    zipped.writestr(relative.as_posix(), contents)

    atomic_write(archive, write)
    return archive


def snapshot_full(run_dir):
    archive = run_dir.parent / f"{run_dir.name}.zip"

    def write(stream):
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as zipped:
            for path in sorted(run_dir.rglob("*")):
                relative = path.relative_to(run_dir)
                if path.is_file() and "cache" not in relative.parts and path.name != "worker.lock":
                    zipped.write(path, relative)

    atomic_write(archive, write)
    return archive


def write_status(run_dir, status):
    atomic_write(run_dir / "execution_status.json", lambda stream: json.dump(status, stream, indent=2), mode="w")


def run_worker(run_dir, command, interval, backup_repo=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("A benchmark worker already owns this run.", flush=True)
            return 0
        log_path = run_dir / "benchmark.log.txt"
        status = {"status": "running", "returncode": None, "worker_pid": os.getpid()}
        write_status(run_dir, status)
        # A private, user-selected destination can protect the numerical archive
        # even if Kaggle loses its entire working directory.
        backup = None
        if backup_repo:
            try:
                from huggingface_hub import HfApi
                backup = HfApi(token=os.environ["HF_BACKUP_TOKEN"])
                if not backup.repo_info(backup_repo, repo_type="dataset").private:
                    raise ValueError("Destination must be a private dataset")
                archive = snapshot_numerical(run_dir)
                backup.upload_file(path_or_fileobj=archive, path_in_repo=f"{run_dir.name}/latest-numerical.zip",
                                   repo_id=backup_repo, repo_type="dataset")
                print("Independent numerical backup verified.", flush=True)
            except Exception as exc:
                print(f"Private backup preflight failed ({type(exc).__name__}); benchmark was not started.", flush=True)
                write_status(run_dir, {"status": "incomplete", "returncode": None, "backup_preflight_failed": True})
                return 1

        def snapshot():
            archive = snapshot_numerical(run_dir)
            print(f"Numerical checkpoint: {archive.name} ({archive.stat().st_size:,} bytes)", flush=True)
            if backup is not None:
                try:
                    backup.upload_file(path_or_fileobj=archive, path_in_repo=f"{run_dir.name}/latest-numerical.zip",
                                       repo_id=backup_repo, repo_type="dataset")
                    print("Independent numerical backup uploaded.", flush=True)
                except Exception as exc:
                    print(f"Numerical backup upload failed ({type(exc).__name__}); will retry.", flush=True)

        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n--- Benchmark start/resume ---\n")
            log.flush()
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            next_snapshot = time.monotonic()
            while process.poll() is None:
                if time.monotonic() >= next_snapshot:
                    try:
                        snapshot()
                    except OSError as exc:
                        print(f"Numerical checkpoint failed ({type(exc).__name__}); will retry.", flush=True)
                    next_snapshot = time.monotonic() + interval
                time.sleep(min(5, interval))
        manifest_path = run_dir / "manifest.json"
        validated = json.loads(manifest_path.read_text()).get("validation_complete", False) if manifest_path.exists() else False
        warning_count = log_path.read_text(errors="replace").count("Bin size was too small in the coarse rasterization phase")
        status = {"returncode": process.returncode, "validation_complete": validated,
                  "rasterizer_overflow_warnings": warning_count,
                  "status": "complete" if process.returncode == 0 and validated and not warning_count else "incomplete"}
        write_status(run_dir, status)
        snapshot()
        archive = snapshot_full(run_dir)
        print(f"Full results archive: {archive.name} ({archive.stat().st_size:,} bytes)", flush=True)
        return process.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=600)
    parser.add_argument("--backup-repo")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.interval <= 0 or len(args.command) < 2 or args.command[0] != "--":
        parser.error("Use a positive interval and supply the benchmark command after --")
    raise SystemExit(run_worker(args.out, args.command[1:], args.interval, args.backup_repo))


if __name__ == "__main__":
    main()
