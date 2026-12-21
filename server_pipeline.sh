#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${MVPA_PYTHON:-python3}

if [[ $# -lt 1 ]]; then
    echo "Usage: bash server_pipeline.sh STAGE [OPTIONS]" >&2
    echo "Stages: preflight, atlas, freeview, glm-mask, lss, anatomy, observed, inference, report, study" >&2
    exit 2
fi
stage=$1
shift

case "$stage" in
    preflight|glm-mask|study)
        exec "$python_bin" "$repo_dir/lab_workflow.py" "$stage" "$@"
        ;;
    atlas|lss)
        if [[ $# -ne 2 ]]; then
            echo "$stage requires CONFIG and OUTPUT" >&2
            exit 2
        fi
        script=$stage.py
        if [[ $stage == atlas ]]; then
            script=atlas_native.py
        fi
        exec "$python_bin" "$repo_dir/$script" "$@"
        ;;
    anatomy|observed|inference)
        if [[ $# -lt 2 ]]; then
            echo "$stage requires MANIFEST and OUTPUT" >&2
            exit 2
        fi
        exec "$python_bin" "$repo_dir/mvpa.py" "$@" --phase "$stage"
        ;;
    report)
        exec "$python_bin" "$repo_dir/report.py" "$@"
        ;;
    freeview)
        if [[ $# -ne 1 || ! -f "$1/COMPLETE" || ! -f "$1/atlas_qc.json" ]]; then
            echo "freeview requires a completed atlas output directory" >&2
            exit 2
        fi
        if [[ -z ${DISPLAY:-} && -z ${WAYLAND_DISPLAY:-} ]]; then
            echo "Freeview requires a graphical session. Review the NIfTI overlays on a workstation or use a remote desktop." >&2
            exit 1
        fi
        atlas_output=$(cd -- "$1" && pwd)
        exec freeview -v "$atlas_output/bold_reference.nii.gz" \
            "$atlas_output/t1_in_bold.nii.gz:opacity=0.4" \
            "$atlas_output/tiers.nii.gz:colormap=heat:opacity=0.35"
        ;;
    *)
        echo "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
