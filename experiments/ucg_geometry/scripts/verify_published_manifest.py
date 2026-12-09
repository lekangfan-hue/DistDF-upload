"""Verify the published P0 inventory against fixed DistDF Git blobs."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import subprocess


def verify(manifest: Path, repo: Path) -> None:
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    git = ["git", "-C", str(repo)]
    trees = {}
    for commit in {row["commit"] for row in rows}:
        entries = subprocess.check_output([*git, "ls-tree", "-r", "-z", commit])
        tree = {}
        for entry in filter(None, entries.split(b"\0")):
            metadata, path = entry.split(b"\t", 1)
            tree[path.decode("utf-8")] = metadata.split()[2].decode("ascii")
        trees[commit] = tree
    checked = {}
    with subprocess.Popen([*git, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
        for row in rows:
            object_id = row["git_blob"]
            if trees[row["commit"]].get(row["path"]) != object_id:
                raise ValueError(f"Frozen revision or path changed: {row['path']}")
            if object_id not in checked:
                reader.stdin.write(object_id.encode("ascii") + b"\n")
                reader.stdin.flush()
                header = reader.stdout.readline().split()
                if len(header) != 3 or header[:2] != [object_id.encode("ascii"), b"blob"]:
                    raise ValueError(f"Cannot read Git blob {object_id}")
                remaining = size = int(header[2])
                digest = hashlib.sha256()
                while remaining:
                    block = reader.stdout.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise EOFError(f"Truncated Git blob {object_id}")
                    digest.update(block)
                    remaining -= len(block)
                if reader.stdout.read(1) != b"\n":
                    raise ValueError(f"Malformed Git blob response: {object_id}")
                checked[object_id] = (size, digest.hexdigest())
            if checked[object_id] != (int(row["bytes"]), row["sha256"]):
                raise ValueError(f"File checksum mismatch: {row['path']}")
        reader.stdin.close()
    print(f"Verified {len(rows)} DistDF inventory entries.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=Path("experiments/ucg_geometry/manifests/original_files_sha256.csv"))
    args = parser.parse_args()
    verify(args.manifest, args.repo)


if __name__ == "__main__":
    main()
