#!/usr/bin/env bash
set -euo pipefail

die() { printf '%s\n' "$*" >&2; exit 1; }

if (( $# == 0 )); then
    printf 'Usage: bash batch_atlas_to_t1.sh PARTICIPANT_NUMBER [NUMBER ...]\n' >&2
    exit 2
fi

subjects=()
declare -A seen=()
for number in "$@"; do
    [[ $number =~ ^[0-9]{1,3}$ ]] || die "Expected a MEMRI2 participant number, got: $number"
    printf -v subject 'sub-MEMR2-%03d' "$((10#$number))"
    [[ ! ${seen[$subject]+known} ]] || die "Duplicate participant: $subject"
    seen[$subject]=1
    subjects+=("$subject")
done

: "${FSLDIR:?Load the lab FSL installation before running this script.}"
export PATH="$FSLDIR/bin:$PATH"
export FSLOUTPUTTYPE=NIFTI_GZ

# Run from the fMRI derivative directory or its parent. An explicit root also works.
if [[ -n ${MEMRI2_PROC_ROOT:-} ]]; then
    proc_root=$MEMRI2_PROC_ROOT
elif [[ -d ./proc ]]; then
    proc_root=$PWD/proc
elif [[ ${PWD##*/} == proc ]]; then
    proc_root=$PWD
else
    die 'Run from the proc directory or its parent, or set MEMRI2_PROC_ROOT to proc.'
fi
[[ -d "$proc_root" ]] || die "Derivatives directory is missing: $proc_root"

standard="$FSLDIR/data/standard"
reference="$standard/MNI152_T1_2mm.nii.gz"
reference_brain="$standard/MNI152_T1_2mm_brain.nii.gz"
reference_mask="$standard/MNI152_T1_2mm_brain_mask.nii.gz"
atlas="$FSLDIR/data/atlases/Juelich/Juelich-prob-2mm.nii.gz"
config="$FSLDIR/etc/flirtsch/T1_2_MNI152_2mm.cnf"

for tool in fslval fslorient bet flirt fnirt fnirtfileutils fslstats invwarp applywarp; do
    command -v "$tool" >/dev/null || die "FSL command missing: $tool"
done
for file in "$reference" "$reference_brain" "$reference_mask" "$atlas" "$config"; do
    [[ -s "$file" && -r "$file" ]] || die "Required FSL file is missing: $file"
done

spatial_grid() {
    local image=$1 axis
    for axis in dim1 dim2 dim3; do
        fslval "$image" "$axis" || return 1
    done
    if [[ $(fslorient -getsformcode "$image") -gt 0 ]]; then
        fslorient -getsform "$image"
    elif [[ $(fslorient -getqformcode "$image") -gt 0 ]]; then
        fslorient -getqform "$image"
    else
        return 1
    fi
}

reference_grid=$(spatial_grid "$reference") || die 'Cannot read the MNI152 reference grid.'
for image in "$reference_brain" "$reference_mask" "$atlas"; do
    image_grid=$(spatial_grid "$image") || die "Cannot read the grid: $image"
    [[ "$image_grid" == "$reference_grid" ]] || die "Grid differs from the 2 mm reference: $image"
done

register_participant() (
    set -euo pipefail
    local t1=$1 output=$2 range
    local affine="$output/t1_to_atlas_affine.mat"
    local coefficients="$output/t1_to_atlas_coeff.nii.gz"
    local warp="$output/atlas_to_t1_warp.nii.gz"

    printf 'Native T1: %s\nTemplate: %s\nAtlas: %s\nFNIRT config: %s\n' \
        "$t1" "$reference" "$atlas" "$config"
    [[ $(fslval "$t1" dim4) -eq 1 ]] || die 'Native T1 must be 3D.'

    echo 'Fitting the affine.'
    bet "$t1" "$output/t1_brain.nii.gz" -R
    flirt -in "$output/t1_brain.nii.gz" -ref "$reference_brain" -dof 12 \
        -searchrx -180 180 -searchry -180 180 -searchrz -180 180 \
        -omat "$affine" -out "$output/t1_affine_qc.nii.gz"

    echo 'Fitting the nonlinear transform.'
    fnirt --in="$t1" --ref="$reference" --config="$config" --aff="$affine" \
        --cout="$coefficients" --logout="$output/fnirt.log"
    fnirtfileutils --in="$coefficients" --ref="$reference" --withaff \
        --jac="$output/final_jacobian.nii.gz"
    range=$(fslstats "$output/final_jacobian.nii.gz" -k "$reference_mask" -R)
    printf '%s\n' "$range" > "$output/jacobian_range.txt"
    printf 'Brain Jacobian range: %s\n' "$range"
    awk 'NF == 2 && ($1 + 0) >= 0.01 && ($2 + 0) <= 100 &&
         ($1 + 0) <= ($2 + 0) { ok = 1 } END { exit !ok }' <<< "$range" ||
        die 'Brain Jacobian outside pilot bounds. Inversion skipped.'

    echo 'Inverting the transform onto the native T1 grid.'
    invwarp --warp="$coefficients" --ref="$t1" --out="$warp"
    applywarp --in="$reference" --ref="$t1" --warp="$warp" --interp=trilinear \
        --out="$output/template_in_t1.nii.gz"
    [[ -s "$warp" && -s "$output/template_in_t1.nii.gz" ]] ||
        die 'The inverse warp or its QC image is missing.'
    {
        printf '%q ' freeview -v "$reference_brain" "$output/t1_affine_qc.nii.gz"
        printf '\n'
        printf '%q ' freeview -v "$t1" "$output/template_in_t1.nii.gz"
        printf '\n'
    } > "$output/freeview_commands.txt"
    printf 'visual_qc=pending\n' > "$output/COMPLETE"
)

output_root=${MEMRI2_ATLAS_T1_OUTPUT:-"$HOME/memri2-atlas-to-t1"}
failures=0
for subject in "${subjects[@]}"; do
    t1="$proc_root/$subject/anat/${subject}_space-orig_desc-preproc_T1w.nii.gz"
    if [[ ! -s "$t1" || ! -r "$t1" ]]; then
        printf '%s: missing native T1 at %s\n' "$subject" "$t1" >&2
        failures=$((failures + 1))
        continue
    fi

    mkdir -p -- "$output_root/$subject"
    output=$(mktemp -d "$output_root/$subject/run.XXXXXX")
    printf '%s: running in %s\n' "$subject" "$output"
    # The worker keeps errexit even when the batch records a participant failure.
    set +e
    register_participant "$t1" "$output" > "$output/registration.log" 2>&1
    status=$?
    set -e
    if (( status > 128 )); then
        exit "$status"
    elif (( status != 0 )); then
        printf '%s: failed. See %s/registration.log\n' "$subject" "$output" >&2
        failures=$((failures + 1))
    else
        printf '%s: ready for visual QC. Warp: %s/atlas_to_t1_warp.nii.gz\n' \
            "$subject" "$output"
    fi
done

printf 'Batch finished. %d participant(s) failed.\n' "$failures"
(( failures == 0 ))
