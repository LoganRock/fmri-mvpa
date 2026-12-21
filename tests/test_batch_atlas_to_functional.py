"""Exercise the batch transform order with stub FSL executables."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "batch_atlas_to_t1.sh"

MOCK_FSL = r"""#!/usr/bin/env bash
set -euo pipefail
tool=${0##*/}
printf '%s %s\n' "$tool" "$*" >> "$MOCK_CALLS"
case "$tool" in
    fslval)
        if [[ $1 == *wrong-grid* && $2 == dim1 ]]; then echo 90
        elif [[ $1 == *Juelich-prob* && $2 == dim4 ]]; then echo 60
        elif [[ $1 == *registration_epi* && $2 == dim4 ]]; then echo 100
        elif [[ $2 == dim4 ]]; then echo 1
        else echo 91; fi ;;
    fslorient)
        if [[ $1 == -getsformcode ]]; then echo 1
        else echo '2 0 0 0 0 2 0 0 0 0 2 0 0 0 0 1'; fi ;;
    fslstats) echo '0.3 2.1' ;;
    bet|fslroi) echo mock > "$2" ;;
    fslmaths) echo mock > "${!#}" ;;
    flirt|convert_xfm)
        for (( i = 1; i < $#; i++ )); do
            if [[ ${!i} == -omat || ${!i} == -out ]]; then
                next=$((i + 1))
                echo mock > "${!next}"
            fi
        done ;;
    *)
        for arg in "$@"; do
            case "$arg" in
                --out=*)
                    echo mock > "${arg#--out=}"
                    if [[ $tool == epi_reg ]]; then
                        echo mock > "${arg#--out=}.mat"
                        echo mock > "${arg#--out=}.nii.gz"
                    fi ;;
                --cout=*|--logout=*|--jac=*) echo mock > "${arg#*=}" ;;
            esac
        done ;;
esac
"""


class BatchAtlasToFunctionalTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.proc = self.root / "proc"
        self.fsl = self.root / "fsl"
        self.func_output = self.root / "functional"
        self.t1_output = self.root / "anatomical"
        self.calls = self.root / "calls"
        self.env = {
            **os.environ,
            "FSLDIR": str(self.fsl),
            "MEMRI2_PROC_ROOT": str(self.proc),
            "MEMRI2_ATLAS_FUNCTIONAL_OUTPUT": str(self.func_output),
            "MEMRI2_ATLAS_T1_OUTPUT": str(self.t1_output),
            "MOCK_CALLS": str(self.calls),
        }
        for suffix in ("", "_brain", "_brain_mask"):
            self.write(self.fsl / f"data/standard/MNI152_T1_2mm{suffix}.nii.gz")
        self.write(self.fsl / "data/atlases/Juelich/Juelich-prob-2mm.nii.gz")
        self.write(self.fsl / "etc/flirtsch/T1_2_MNI152_2mm.cnf")
        self.write(
            self.fsl / "data/atlases/Juelich.xml",
            '\n'.join(
                f'<label index="{index}" x="0">GM Primary auditory cortex {label}</label>'
                for index, label in enumerate(("TE1.0 L", "TE1.0 R", "TE1.1 L", "TE1.1 R"), 42)
            ),
        )
        stub = self.fsl / "bin/mock"
        self.write(stub, MOCK_FSL)
        stub.chmod(0o755)
        for name in (
            "fslval", "fslorient", "fslstats", "bet", "flirt", "fnirt",
            "fnirtfileutils", "invwarp", "applywarp", "epi_reg", "convert_xfm",
            "convertwarp", "fslmaths", "fslroi",
        ):
            (stub.parent / name).symlink_to(stub.name)

    def write(self, path, text="mock\n"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def participant(self, number, mismatch=False):
        subject = f"sub-MEMR2-{number:03d}"
        directory = self.proc / subject
        self.write(directory / f"anat/{subject}_space-orig_desc-preproc_T1w.nii.gz")
        bold = self.write(directory / "target_bold.nii.gz")
        name = "wrong-grid_registration_epi.nii.gz" if mismatch else "registration_epi.nii.gz"
        epi = self.write(directory / name)
        return f"{subject}\t{bold}\t{epi}\n"

    def run_batch(self, *args):
        return subprocess.run(
            ["bash", str(SCRIPT), *args], env=self.env, text=True, capture_output=True
        )

    def test_composes_both_transforms_before_resampling_core_maps(self):
        manifest = self.write(
            self.root / "refs with space.tsv",
            "participant_id\ttarget_bold\tregistration_epi\n" + self.participant(1),
        )
        result = self.run_batch("--functional-inputs", str(manifest), "1")
        attempts = list(self.func_output.glob("sub-MEMR2-001/run.*"))
        self.assertEqual(result.returncode, 0, result.stderr + self.calls.read_text())
        self.assertEqual(len(attempts), 1)
        output = attempts[0]
        self.assertEqual((output / "COMPLETE").read_text(), "visual_qc=pending\n")
        self.assertEqual(len(list(output.glob("*_space-native_prob.nii.gz"))), 4)
        calls = self.calls.read_text().splitlines()
        stages = ("invwarp ", "epi_reg ", "convert_xfm ", "convertwarp ", "fslroi ")
        order = [next(i for i, line in enumerate(calls) if line.startswith(stage)) for stage in stages]
        self.assertEqual(order, sorted(order))
        self.assertIn(f"--warp1={output}/atlas_to_t1_warp.nii.gz", calls[order[3]])
        self.assertIn(f"--postmat={output}/t1_to_functional.mat", calls[order[3]])
        self.assertIn("--relout", calls[order[3]])
        self.assertTrue(calls[order[4]].endswith(" 42 1"))

    def test_rejects_mismatched_grid_and_keeps_atlas_only_mode(self):
        manifest = self.write(
            self.root / "refs.tsv",
            "participant_id\ttarget_bold\tregistration_epi\n"
            + self.participant(1, mismatch=True)
            + self.participant(2),
        )
        result = self.run_batch("--functional-inputs", str(manifest), "1", "2")
        self.assertEqual(result.returncode, 1)
        self.assertIn("grids differ", next(
            self.func_output.glob("sub-MEMR2-001/run.*/registration.log")
        ).read_text())
        self.assertEqual(len(list(self.func_output.glob("sub-MEMR2-002/run.*/COMPLETE"))), 1)
        self.calls.unlink()
        result = self.run_batch("1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list(self.t1_output.glob("sub-MEMR2-001/run.*/COMPLETE"))), 1)
        self.assertNotIn("epi_reg ", self.calls.read_text())
