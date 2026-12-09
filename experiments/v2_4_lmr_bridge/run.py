"""Run the audited V2.4 design with resumable independent seed panels."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .protocol import ROOT, STUDY, allocations, bind_fdg, config, sha

OUTPUT = ROOT / "outputs/V2.4"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")
        temporary = Path(file.name)
    temporary.replace(path)


def signature(dependencies):
    pins = {name: sha(STUDY / name) for name in ("config.yaml", "protocol.py", "boundary.py", "engine.py", "run.py", "validation.py")}
    return hashlib.sha256(json.dumps([dependencies, pins], sort_keys=True).encode()).hexdigest(), pins


def execute(args, cfg, dependencies, sig, pins):
    from .engine import panel

    stage = args.stage
    seeds = cfg["formal_seeds" if stage == "formal" else "pilot_seeds"]
    selected = args.seeds or seeds
    if not set(selected).issubset(seeds):
        raise ValueError("Seed outside the fixed phase allocation.")
    if stage == "formal":
        decision = json.loads((OUTPUT / "p3_decision.json").read_text())
        if decision["formal_status"] != "go_staged" or decision["signature"] != sig:
            raise ValueError("Formal stage requires a reviewed P3 decision and matching frozen configuration.")
    if args.family == "garch":
        boundary = json.loads((OUTPUT / "boundary_validation.json").read_text())
        if not boundary["passed"] or boundary["signature"] != sig:
            raise ValueError("GARCH requires its validated boundary filter.")
    cells = allocations(cfg, stage)
    for seed in selected:
        folder = OUTPUT / stage / args.family
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"s{seed}.npz"
        log = path.with_suffix(".json")
        if log.exists() and path.exists():
            done = json.loads(log.read_text())
            if done["signature"] != sig or done["archive_sha256"] != sha(path):
                raise ValueError(f"Existing completed run differs from its manifest: {path}")
            print(f"{stage} {args.family} {seed} verified existing run", flush=True)
            continue
        saved = None
        if stage == "p2":
            previous = OUTPUT / "p1" / args.family / path.name
            before = json.loads(previous.with_suffix(".json").read_text())
            if before["signature"] != sig or before["archive_sha256"] != sha(previous) or not before["all_references_passed"]:
                raise ValueError("P2 requires the audited, successful P1 seed.")
            with np.load(previous, allow_pickle=False) as old:
                saved = dict(old)
        raw, meta = panel(args.family, seed, cells, cfg, args.device, saved=saved)
        with NamedTemporaryFile(mode="wb", dir=folder, delete=False) as file:
            np.savez_compressed(file, **raw)
            temporary = Path(file.name)
        temporary.replace(path)
        write_json(log, meta | {
            "signature": sig, "stage": stage, "archive_sha256": sha(path), "bytes": path.stat().st_size,
            "source_sha256": pins, "dependency_sha256": dependencies,
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "environment": {"python": platform.python_version(), **{key: version(key) for key in ("numpy", "torch", "scipy", "PyYAML")},
                            "device": args.device, "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None},
        })
        print(f"{stage} {args.family} seed={seed} references={meta['all_references_passed']} seconds={meta['seconds']:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validate", "p1", "p2", "formal"])
    parser.add_argument("--fdg-root", type=Path, default=ROOT.parent / "FDG-Net")
    parser.add_argument("--family", choices=["gaussian", "garch", "rs_var"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.empty(1, device=args.device)
    cfg = config()
    dependencies = bind_fdg(args.fdg_root, cfg)
    sig, pins = signature(dependencies)
    if args.stage == "validate":
        from .validation import audit_boundary

        rows = audit_boundary(cfg, args.device)
        passed = all(row["passed"] for row in rows)
        write_json(OUTPUT / "boundary_validation.json", dict(signature=sig, passed=passed, rows=rows))
        print(f"GARCH boundary validation {sum(row['passed'] for row in rows)}/{len(rows)}", flush=True)
        if not passed:
            raise SystemExit("At least one GARCH boundary validation cell failed.")
    else:
        if args.family is None:
            parser.error("--family is required for an experiment stage")
        execute(args, cfg, dependencies, sig, pins)


if __name__ == "__main__":
    main()
