"""Exercise study-sized native geometry and a capped draw workload using synthetic betas."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import nibabel as nib
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvpa import (CLASSES, FIT_COLUMNS, TIERS, assignments_for, cached_predictor,
                  decode, image_like, load_participant)


def main():
    rng = np.random.default_rng(2026)
    labels = np.concatenate([rng.permutation(4) for _ in range(6)])
    draws, weights = assignments_for({
        "mode": "independent_uniform_within_block",
        "assignment_verified": True,
        "documentation": "Synthetic independent, uniformly assigned blocks.",
    }, ["synthetic"], [labels], Path("."))
    assert weights is None and draws.shape == (10_000, 1, 24)
    np.testing.assert_array_equal(np.sort(draws.reshape(-1, 4), axis=1),
                                  np.broadcast_to(np.arange(4), (60_000, 4)))

    with TemporaryDirectory(prefix="mvpa-native-beta-") as directory:
        root = Path(directory)
        shape = (80, 80, 60)
        affine = np.diag([2.4, 2.4, 2.4, 1.])
        reference = nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), affine)
        tiers = np.zeros(shape, dtype=np.uint8)
        sides = np.zeros_like(tiers)
        middle_voxels = []
        for side, start in enumerate((16, 56), 1):
            for tier in range(1, 4):
                y = 16 + 7 * (tier - 1)
                cube = np.s_[start:start + 7, y:y + 7, 23:30]
                tiers[cube] = tier
                sides[cube] = side
                middle_voxels.append((start + 3, y + 3, 26))
        betas = np.zeros((*shape, 24), dtype=np.float32)
        betas[tiers > 0] = (
            rng.normal(0, 0.20, (int((tiers > 0).sum()), 24)) +
            rng.normal(0, 1, (int((tiers > 0).sum()), 4))[:, labels]
        )
        spec = {"tiers": "tiers.nii.gz", "hemispheres": "hemispheres.nii.gz",
                "betas": "betas.nii.gz", "tier_qc": [True, True, True]}
        for key, values in (("tiers", tiers), ("hemispheres", sides), ("betas", betas)):
            nib.save(image_like(values, reference), root / spec[key])

        counts = {}
        for variant, minimum, coverage, cross_tier in (
            ("primary", 17, 0.70, False), ("strict", 25, 0.80, False),
            ("cross-tier", 17, 0.70, True),
        ):
            qc, prepared = load_participant(spec, root, minimum, coverage, cross_tier,
                                            anatomy_only=variant != "primary",
                                            require_bilateral_centers=True)
            assert qc["unmasked_lattice_voxels"] == 33
            counts[variant] = {r["tier"]: (r["geometrically_valid_centers"], r["eligible"])
                               for r in qc["regions"]}
            if variant == "primary":
                primary = prepared
        assert all(counts["primary"][tier][1] for tier in TIERS)
        assert all(counts["cross-tier"][tier][0] > counts["primary"][tier][0] for tier in TIERS)
        assert all(not counts["strict"][tier][1] for tier in TIERS)

        _, coordinates, _, _, spheres, valid, data = primary
        indices = {tuple(ijk): i for i, ijk in enumerate(coordinates)}
        scenarios = np.vstack([labels, draws[:8, 0]])
        start = perf_counter()
        with threadpool_limits(limits=1):
            for ijk in middle_voxels:
                center = indices[ijk]
                assert valid[center] and len(spheres[center]) == 33
                features = data[:, spheres[center]]
                for target in (None, *range(len(CLASSES))):
                    binary = target is not None
                    cache, _ = cached_predictor(features, binary)
                    for i, schedule in enumerate(scenarios):
                        y = (schedule == target).astype(np.int8) if binary else schedule
                        fits = np.zeros(len(FIT_COLUMNS), dtype=np.int64)
                        score, predictions, _ = decode(features, y, binary, fits, cached=cache)
                        assert 0 <= score <= 1 and predictions.shape == (24,)
                        if i == 0:
                            assert score >= .90, (ijk, target, score)
        print(f"Grid {shape} at 2.4 mm, {int((tiers > 0).sum())} labeled voxels")
        print("Geometrically valid centers and eligibility by variant:", counts)
        print(f"Six 33-feature centers, five tasks, observed plus eight draws: "
              f"{perf_counter() - start:.2f} s")
        input_bytes = sum(p.stat().st_size for p in root.iterdir())
        print(f"Compressed synthetic masks and betas: {input_bytes} bytes")


if __name__ == "__main__":
    main()
