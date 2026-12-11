import numpy as np
import pytest

from minimol import cds_tiling as t


@pytest.mark.parametrize("length", [1024, 1025, 1790, 230218])
def test_native_tiling_covers_every_base_and_preserves_strand_coordinates(length):
    offsets = t.starts(length)
    tracks = np.stack(
        [
            np.stack([np.arange(x, x + 1024) / length, 1 - np.arange(x, x + 1024) / length])
            for x in offsets
        ]
    )
    merged, counts = t.merge(length, offsets, tracks)
    assert merged.shape == (2, length)
    assert counts.min() >= 1
    assert offsets[0] == 0 and offsets[-1] + 1024 == length
    np.testing.assert_allclose(merged[0], np.arange(length) / length, atol=1e-7)
    np.testing.assert_allclose(merged[1], 1 - np.arange(length) / length, atol=1e-7)


def test_non_native_shapes_missing_tiles_and_invalid_values_fail():
    for length in [1023, True, 3.5]:
        with pytest.raises(ValueError):
            t.starts(length)
    with pytest.raises(ValueError, match="coordinates"):
        t.merge(2000, [0], np.zeros((1, 2, 1024)))
    offsets = t.starts(2000)
    with pytest.raises(ValueError, match="native tile"):
        t.merge(2000, offsets, np.zeros((len(offsets), 2, 1020)))
    invalid = np.zeros((len(offsets), 2, 1024))
    invalid[0, 0, 500] = np.nan
    with pytest.raises(ValueError, match="bounded"):
        t.merge(2000, offsets, invalid)


def test_tile_internal_edges_are_excluded_but_chromosome_ends_retained():
    offsets = t.starts(3000)
    tracks = np.ones((len(offsets), 2, 1024))
    for i, x in enumerate(offsets):
        if x > 0:
            tracks[i, :, :129] = 0
        if x + 1024 < 3000:
            tracks[i, :, -129:] = 0
    merged, _ = t.merge(3000, offsets, tracks)
    assert np.all(merged == 1)


def test_predict_uses_only_native_windows_and_fixed_member_count(monkeypatch):
    from minimol import research_cds_reference as reference

    class Model:
        def to(self, device):
            assert device == "cpu"

    seen = []
    monkeypatch.setattr(reference, "runtime", lambda run: (Model(), dict(seed=run)))

    def probability(model, codes, device):
        assert codes.shape[1] == 1024 and len(codes) <= 32
        seen.append(codes)
        return np.broadcast_to(np.array([0.25, 0.75])[None, :, None], (len(codes), 2, 1024)).copy()

    monkeypatch.setattr(reference, "probability", probability)
    result, info = t.predict("ACGTN" * 800, [11, 29, 47])
    assert result.shape == (2, 4000) and len(seen) == 3
    assert info["min_coverage"] == 1
    assert np.all(result[0] == 0.25) and np.all(result[1] == 0.75)
    with pytest.raises(ValueError, match="three-seed"):
        t.predict("A" * 2000, [11])
    with pytest.raises(ValueError, match="ACGTN"):
        t.predict("A" * 2000 + "R", [11, 29, 47])


def test_reference_cds_fasta_parser_preserves_headers_and_complete_sequences(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from benchmark_carbon_gene_pipeline_v1 import records

    values = list(records(">lcl|NC_001133.9_cds_A [gene=A]\nATG\nTAA\n>lcl|OTHER_cds_B\nACGT\n"))
    assert values == [(">lcl|NC_001133.9_cds_A [gene=A]", "ATGTAA"), (">lcl|OTHER_cds_B", "ACGT")]
