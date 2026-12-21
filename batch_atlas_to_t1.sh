#!/usr/bin/env bash
set -euo pipefail

die() { printf '%s\n' "$*" >&2; exit 1; }

functional_inputs=''
if [[ ${1:-} == --functional-inputs ]]; then
    (( $# >= 3 )) || die 'Usage: batch_atlas_to_t1.sh --functional-inputs INPUTS.tsv NUMBER [NUMBER ...]'
    functional_inputs=$2
    [[ -s "$functional_inputs" && -r "$functional_inputs" ]] || die 'Cannot read functional inputs TSV.'
    shift 2
fi

if (( $# == 0 )); then
    printf 'Usage: bash batch_atlas_to_t1.sh [--functional-inputs INPUTS.tsv] PARTICIPANT_NUMBER [NUMBER ...]\n' >&2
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

declare -A target_bolds=() registration_epis=()
if [[ -n "$functional_inputs" ]]; then
    tab=$'\t'
    row_pattern="^(sub-MEMR2-[0-9]{3})${tab}(/[^$tab]+)${tab}(/[^$tab]+)$"
    {
        IFS= read -r header || die 'Missing functional inputs TSV header.'
        [[ "$header" == $'participant_id\ttarget_bold\tregistration_epi' ]] ||
            die 'Expected TSV columns: participant_id, target_bold, registration_epi.'
        line=1
        while IFS= read -r row || [[ -n $row ]]; do
            line=$((line + 1))
            [[ $row =~ $row_pattern ]] || die "Expected an ID and two absolute paths on TSV line $line."
            id=${BASH_REMATCH[1]}
            [[ ! ${target_bolds[$id]+known} ]] || die "Duplicate functional inputs for $id."
            target_bolds[$id]=${BASH_REMATCH[2]}
            registration_epis[$id]=${BASH_REMATCH[3]}
        done
    } < "$functional_inputs"
fi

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

required_tools=(fslval fslorient bet flirt fnirt fnirtfileutils fslstats invwarp applywarp)
if [[ -n "$functional_inputs" ]]; then
    required_tools+=(epi_reg convert_xfm convertwarp fslmaths fslroi)
fi
for tool in "${required_tools[@]}"; do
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

# Resolve the pilot parcels from the installed atlas XML so volume order can vary.
parcels=(left_Te1.0 right_Te1.0 left_Te1.1 right_Te1.1)
parcel_labels=('TE1.0 L' 'TE1.0 R' 'TE1.1 L' 'TE1.1 R')
parcel_indices=()
if [[ -n "$functional_inputs" ]]; then
    atlas_xml="$FSLDIR/data/atlases/Juelich.xml"
    [[ -r "$atlas_xml" ]] || die "Cannot read atlas labels: $atlas_xml"
    atlas_volumes=$(fslval "$atlas" dim4)
    for label in "${parcel_labels[@]}"; do
        index=$(awk -v label="$label" '
            /<label[[:space:]]/ && match($0, /index="[0-9]+"/) {
                index_value = substr($0, RSTART + 7, RLENGTH - 8)
                name = $0
                sub(/^[^>]*>/, "", name)
                sub(/<\/label>.*/, "", name)
                sub(/[[:space:]]+$/, "", name)
                if (toupper(name) == label ||
                    substr(toupper(name), length(name) - length(label)) == " " label)
                    print index_value
            }
        ' "$atlas_xml")
        [[ $index =~ ^[0-9]+$ && $index -lt $atlas_volumes ]] ||
            die "Expected one valid atlas volume for $label."
        parcel_indices+=("$index")
    done
fi

register_functional() {
    local t1=$1 output=$2 epi=$3
    local func_ref="$output/functional_reference.nii.gz"
    local matrix="$output/t1_to_functional.mat"
    local warp="$output/atlas_to_functional_warp.nii.gz"
    local index name
    local overlays=()

    echo 'Fitting the functional-to-T1 boundary-based registration.'
    if [[ $(fslval "$epi" dim4) -gt 1 ]]; then
        fslmaths "$epi" -Tmean "$func_ref"
    else
        fslmaths "$epi" "$func_ref"
    fi
    epi_reg --epi="$func_ref" --t1="$t1" --t1brain="$output/t1_brain.nii.gz" \
        --out="$output/functional_to_t1"
    convert_xfm -omat "$matrix" -inverse "$output/functional_to_t1.mat"

    echo 'Composing atlas-to-native-T1 and native-T1-to-functional transforms.'
    convertwarp --ref="$func_ref" --warp1="$output/atlas_to_t1_warp.nii.gz" \
        --postmat="$matrix" --relout --out="$warp"
    [[ -s "$warp" ]] || die 'The composed functional warp is missing.'
    flirt -in "$t1" -ref "$func_ref" -applyxfm -init "$matrix" \
        -out "$output/t1_in_functional.nii.gz"

    for index in "${!parcels[@]}"; do
        name=${parcels[$index]}
        fslroi "$atlas" "$output/atlas_$name.nii.gz" "${parcel_indices[$index]}" 1
        applywarp --in="$output/atlas_$name.nii.gz" --ref="$func_ref" --warp="$warp" \
            --rel --interp=trilinear --out="$output/${name}_space-native_prob.nii.gz"
        [[ -s "$output/${name}_space-native_prob.nii.gz" ]] || die "Missing functional map for $name."
        overlays+=("$output/${name}_space-native_prob.nii.gz")
    done

    {
        printf '%q ' freeview -v "$t1" "$output/functional_to_t1.nii.gz"
        printf '\n'
        printf '%q ' freeview -v "$func_ref" "$output/t1_in_functional.nii.gz" "${overlays[@]}"
        printf '\n'
    } >> "$output/freeview_commands.txt"
}

register_participant() (
    set -euo pipefail
    local t1=$1 output=$2 bold=$3 epi=$4 range bold_grid epi_grid
    local affine="$output/t1_to_atlas_affine.mat"
    local coefficients="$output/t1_to_atlas_coeff.nii.gz"
    local warp="$output/atlas_to_t1_warp.nii.gz"

    printf 'Native T1: %s\nTemplate: %s\nAtlas: %s\nFNIRT config: %s\n' \
        "$t1" "$reference" "$atlas" "$config"
    [[ $(fslval "$t1" dim4) -eq 1 ]] || die 'Native T1 must be 3D.'

    if [[ -n "$bold" ]]; then
        printf 'Target BOLD: %s\nRegistration EPI: %s\n' "$bold" "$epi"
        bold_grid=$(spatial_grid "$bold") || die 'Cannot read the target BOLD grid.'
        epi_grid=$(spatial_grid "$epi") || die 'Cannot read the registration EPI grid.'
        [[ "$bold_grid" == "$epi_grid" ]] || die 'Target BOLD and registration EPI grids differ.'
    fi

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
    if [[ -n "$bold" ]]; then
        register_functional "$t1" "$output" "$epi"
    fi
    printf 'visual_qc=pending\n' > "$output/COMPLETE"
)

if [[ -n "$functional_inputs" ]]; then
    output_root=${MEMRI2_ATLAS_FUNCTIONAL_OUTPUT:-"$HOME/memri2-atlas-to-functional"}
    warp_name=atlas_to_functional_warp.nii.gz
else
    output_root=${MEMRI2_ATLAS_T1_OUTPUT:-"$HOME/memri2-atlas-to-t1"}
    warp_name=atlas_to_t1_warp.nii.gz
fi
failures=0
for subject in "${subjects[@]}"; do
    t1="$proc_root/$subject/anat/${subject}_space-orig_desc-preproc_T1w.nii.gz"
    if [[ ! -s "$t1" || ! -r "$t1" ]]; then
        printf '%s: missing native T1 at %s\n' "$subject" "$t1" >&2
        failures=$((failures + 1))
        continue
    fi

    bold=${target_bolds[$subject]:-}
    epi=${registration_epis[$subject]:-}
    if [[ -n "$functional_inputs" &&
          ( ! -s "$bold" || ! -r "$bold" || ! -s "$epi" || ! -r "$epi" ) ]]; then
        printf '%s: missing or unreadable functional inputs.\n' "$subject" >&2
        failures=$((failures + 1))
        continue
    fi
    mkdir -p -- "$output_root/$subject"
    output=$(mktemp -d "$output_root/$subject/run.XXXXXX")
    printf '%s: running in %s\n' "$subject" "$output"
    # The worker keeps errexit even when the batch records a participant failure.
    set +e
    register_participant "$t1" "$output" "$bold" "$epi" > "$output/registration.log" 2>&1
    status=$?
    set -e
    if (( status > 128 )); then
        exit "$status"
    elif (( status != 0 )); then
        printf '%s: failed. See %s/registration.log\n' "$subject" "$output" >&2
        failures=$((failures + 1))
    else
        printf '%s: ready for visual QC. Warp: %s/%s\n' \
            "$subject" "$output" "$warp_name"
    fi
done

printf 'Batch finished. %d participant(s) failed.\n' "$failures"
(( failures == 0 ))
