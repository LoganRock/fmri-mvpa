"""Prepare and run the approved lab analysis from an assembled manifest."""

import argparse
import fcntl
import hashlib
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
DEPENDENCIES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "nilearn": "nilearn",
    "nibabel": "nibabel",
    "pandas": "pandas",
    "joblib": "joblib",
    "threadpoolctl": "threadpoolctl",
    "matplotlib": "matplotlib",
}
REGISTRATION_TOOLS = ("mri_convert", "flirt", "fnirt", "invwarp", "convert_xfm", "convertwarp", "applywarp")


def preflight(analysis_only):
    if sys.version_info < (3, 11):
        raise ValueError("Use Python 3.11 or newer")
    print(f"Python {sys.version.split()[0]} at {sys.executable}")
    errors = []
    for package, module in DEPENDENCIES.items():
        try:
            importlib.import_module(module)
            print(f"{package} {version(package)}")
        except (ImportError, OSError) as error:
            errors.append(f"{package}: {error}")
    if not analysis_only:
        for command in REGISTRATION_TOOLS:
            path = shutil.which(command)
            if path:
                print(f"{command} {path}")
            else:
                errors.append(f"{command}: missing from PATH")
        print(f"Freeview: {shutil.which('freeview') or 'review overlays on a workstation'}")
    if errors:
        raise ValueError("Preflight failed\n" + "\n".join(errors))


def prepare_mask(atlas_output, destination):
    import nibabel as nib
    import numpy as np
    from nilearn.image import binarize_img

    from atlas_native import load_volume

    if not (atlas_output / "COMPLETE").is_file():
        raise ValueError("Use a completed study atlas output directory")
    tiers = load_volume(atlas_output / "tiers.nii.gz")
    values = np.asarray(tiers.dataobj)
    if not np.isin(values, (0, 1, 2, 3)).all() or not np.any(values):
        raise ValueError("Study atlas output must contain nonempty tier labels 1–3")
    if not destination.name.endswith(".nii.gz"):
        raise ValueError("The mask destination must end in .nii.gz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        temporary = Path(work) / destination.name
        mask = binarize_img(tiers, threshold=0, two_sided=False, copy_header=True)
        nib.save(mask, temporary)
        # Publish atomically and preserve any existing destination.
        destination.hardlink_to(temporary)
    print(f"GLM mask: {destination}")


def run(script, *arguments):
    command = [sys.executable, str(ROOT / script), *map(str, arguments)]
    subprocess.run(command, check=True)


def study(args):
    manifest, output = args.manifest.resolve(), args.output.resolve()
    atlas = args.group_atlas.resolve() if args.group_atlas else None
    if atlas is not None and args.phase != "inference":
        raise ValueError("Group-space Holm maps require --phase inference")
    if not manifest.is_file() or (atlas is not None and not atlas.is_file()):
        raise ValueError("Check the manifest and group atlas configuration paths")
    plan = {"manifest": str(manifest), "phase": args.phase, "variant": args.variant,
            "group_atlas": str(atlas) if atlas else None}
    output.mkdir(parents=True, exist_ok=args.resume)
    state = output / "workflow.json"
    with (output / ".workflow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Workflow already running in {output}") from error

        if state.exists():
            if json.loads(state.read_text()) != plan:
                raise ValueError("Use the original workflow options when resuming")
        else:
            pending = output / ".workflow.tmp"
            pending.write_text(json.dumps(plan, indent=2) + "\n")
            pending.replace(state)

        for phase, name in (("anatomy", "anatomy"), (args.phase, "results")):
            stage = output / name
            resume = ["--resume"] if stage.is_dir() else []
            run("mvpa.py", manifest, stage, "--phase", phase, "--variant", args.variant,
                "--jobs", args.jobs, *resume)
        report = output / "report"
        if not report.exists():
            map_options = ["--group-atlas", atlas] if atlas else []
            run("report.py", output / "results", report, *map_options)
        if not (report / "index.html").is_file():
            raise ValueError(f"Report directory is incomplete: {report}")
        if atlas:
            provenance = json.loads((report / "group_map_provenance.json").read_text())
            for filename, expected in provenance["input_sha256"].items():
                with Path(filename).open("rb") as handle:
                    actual = hashlib.file_digest(handle, "sha256").hexdigest()
                if actual != expected:
                    raise ValueError("Group atlas inputs changed. Use the report stage with a new output directory.")
        print(f"Open {report / 'index.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    check = stages.add_parser("preflight", help="Check Python dependencies and lab commands")
    check.add_argument("--analysis-only", action="store_true", help="Check Python stages only")
    mask = stages.add_parser("glm-mask", help="Make an LSS binary mask from the assigned atlas tiers")
    mask.add_argument("atlas_output", type=Path)
    mask.add_argument("output", type=Path)
    workflow = stages.add_parser("study", help="Run anatomy, decoding and reporting")
    workflow.add_argument("manifest", type=Path)
    workflow.add_argument("output", type=Path)
    workflow.add_argument("--phase", choices=("observed", "inference"), default="observed")
    workflow.add_argument("--variant", choices=("primary", "cross-tier", "strict"), default="primary")
    workflow.add_argument("--jobs", type=int, default=1)
    workflow.add_argument("--group-atlas", type=Path)
    workflow.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        if args.stage == "preflight":
            preflight(args.analysis_only)
        elif args.stage == "glm-mask":
            prepare_mask(args.atlas_output, args.output)
        else:
            study(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{args.stage}: {error}\n")


if __name__ == "__main__":
    main()
