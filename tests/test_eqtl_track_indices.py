import pytest

from scripts.eqtl.benchmark import _track_indices

ZEMKE2023_RNA = [
    "ASC", "Endo", "L2_3_IT", "L4_5_IT", "L5_6_NP", "L5_ET", "L5_IT", "L6_CT", "L6_IT", "L6_IT_CAR3",
    "L6b", "LAMP5", "MGC", "ODC", "OPC", "PVALB", "SNCG", "SST", "VIP", "VLMC",
]


def test_track_indices_follow_head_labels():
    indices = _track_indices(ZEMKE2023_RNA)
    named = {group: [ZEMKE2023_RNA[i] for i in positions] for group, positions in indices.items()}
    assert named["MGC"] == ["MGC"]
    assert named["ODC"] == ["ODC"]
    assert named["OPC"] == ["OPC"]
    assert named["INH"] == ["LAMP5", "PVALB", "SNCG", "SST", "VIP"]
    assert "L5_IT" not in named["EXC"] and "L6_IT" in named["EXC"]


def test_track_indices_reject_missing_labels():
    with pytest.raises(ValueError, match="L6_IT"):
        _track_indices([label for label in ZEMKE2023_RNA if label != "L6_IT"])


def test_score_model_reports_signed_effects(monkeypatch):
    import numpy as np

    from scripts.eqtl import benchmark

    window, n_bins = 1024, 8
    gene = benchmark.Gene("chr1", 600, 900, "+")
    record = benchmark.Record("Ast", "G1", "chr1", 700, "A", "C", 0.9, 1, "ASC", gene)

    class Extractor:
        def extract(self, interval):
            return "A" * window

    class Encoder:
        def encode(self, seq):
            return np.eye(4, dtype=np.float32)[["ACGT".index(base) for base in seq]]

    class Genome:
        Interval = staticmethod(lambda chrom, start, end: (chrom, start, end))

    def fake_predict(model, batch):
        # The alternate allele C lowers every track by 0.5 in every bin.
        is_alt = batch[:, record.pos - (gene.tss - window // 2), 1] > 0.5
        out = np.ones((batch.shape[0], n_bins, len(ZEMKE2023_RNA)), dtype=np.float32)
        out[is_alt] -= 0.5
        return out

    monkeypatch.setattr(benchmark, "_predict", fake_predict)
    effects = {"tss": [], "gene": [], "tss_signed": [], "gene_signed": []}
    rows = benchmark.score_model(
        None, [record], extractor=Extractor(), encoder=Encoder(), genome=Genome(), batch_size=1, ref_batch_size=1,
        window=window, track_labels=ZEMKE2023_RNA, track_effects=effects,
    )
    assert rows[0]["gene_effect"] == pytest.approx(0.5) and rows[0]["gene_effect_signed"] == pytest.approx(-0.5)
    assert rows[0]["tss_effect_signed"] == pytest.approx(-0.5)
    assert np.allclose(effects["gene_signed"][0], -0.5) and np.allclose(effects["gene"][0], 0.5)
