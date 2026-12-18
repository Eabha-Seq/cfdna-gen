"""Integration and unit tests for the migrated ``cfdna_gen.domains.nipt`` domain."""

from __future__ import annotations

import gzip
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cfdna_gen._version import __version__
from cfdna_gen.domains.nipt import (
    DEFAULT_BASE_SEED,
    ENGINE_NAME,
    ENGINE_VERSION,
    EUPLOID_ALIASES,
    WORKER_REFERENCE,
    build_catalogue_plan,
    canonical_condition_slug,
    derive_cli_generate_seed,
    derive_sample_seed,
    derive_sample_seed_for_spec,
    fresh_entropy,
    load_condition_registry,
    make_nipt_generator,
    make_v26_generator,
    mixed_coverage,
    parse_bins_bed_text,
    parse_statistics_text,
    parse_wisecondorx_zscores,
    require_canonical_condition_slug,
    require_condition_name,
    resolve_condition_name,
)


def _read_fastq_first_n(path: Path, limit: int = 50) -> list[tuple[str, str, str, str]]:
    records = []
    with gzip.open(path, "rt", encoding="ascii", newline="\n") as handle:
        for _ in range(limit):
            h = handle.readline()
            if not h:
                break
            s = handle.readline().rstrip("\n")
            p = handle.readline().rstrip("\n")
            q = handle.readline().rstrip("\n")
            records.append((h.rstrip("\n"), s, p, q))
    return records


class TestConditionCatalogue:
    def test_loads_all_107_conditions(self):
        registry = load_condition_registry()
        assert len(registry) == 107

        for name in (
            "Trisomy 21",
            "Trisomy 18",
            "Trisomy 13",
            "Sickle Cell Anemia",
        ):
            cond = registry.get(name)
            assert cond is not None, f"Missing expected condition {name!r}"
            assert cond.name == name

    def test_resolution_aliases_and_euploid(self):
        registry = load_condition_registry()
        assert resolve_condition_name("T21", registry) == "Trisomy 21"
        assert require_condition_name("trisomy_18", registry) == "Trisomy 18"
        assert canonical_condition_slug("T13", registry) == "trisomy_13"
        assert require_canonical_condition_slug("euploid", registry) == "euploid"
        for alias in EUPLOID_ALIASES:
            assert canonical_condition_slug(alias, registry) == "euploid"


class TestNiptGeneratorAndDosage:
    @pytest.fixture(scope="class")
    def gen(self):
        g = make_v26_generator(synthetic=True, backend="cpu", seed=0)
        try:
            yield g
        finally:
            g.close()

    def test_constants_and_aliases(self):
        assert make_nipt_generator is make_v26_generator
        assert ENGINE_NAME == "FastCfDNAEngine"
        assert ENGINE_VERSION == __version__ == "2.7.0"
        assert WORKER_REFERENCE == "data/genomics_downloads/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa"

    @pytest.mark.parametrize(
        "condition,chrom,expected_fetal_factor",
        [
            ("Trisomy 21", "21", 1.5),
            ("Trisomy 18", "18", 1.5),
            ("Trisomy 13", "13", 1.5),
            ("euploid", "21", 1.0),
        ],
    )
    def test_catalogue_plan_dosage_ratios(self, gen, condition, chrom, expected_fetal_factor):
        ff = 0.12
        plan = gen.plan(condition, fetal_fraction=ff)
        start, end = gen.sampler.get_chromosome_bins(chrom)
        mod_slice = plan.modifier[start:end]
        assert np.allclose(mod_slice, expected_fetal_factor)

        expected_mixed = (1.0 - ff) * 1.0 + ff * expected_fetal_factor
        mixed = mixed_coverage(ff, plan.modifier)
        assert np.allclose(mixed[start:end], expected_mixed)

        # Verify hooks carry fetal regional_dosage matching modifier and zero latents metadata
        assert plan.hooks.metadata["fetal_only_dosage"] is True
        assert plan.hooks.fetal_fraction == pytest.approx(ff)
        assert len(plan.hooks.contributors) == 2

    def test_deterministic_paired_pe150_fastq_generation(self, gen, tmp_path):
        for cond, slug in (
            ("Trisomy 21", "t21"),
            ("Trisomy 18", "t18"),
            ("Trisomy 13", "t13"),
            ("euploid", "euploid"),
        ):
            out_a = tmp_path / f"{slug}_a"
            out_b = tmp_path / f"{slug}_b"
            stats_a = gen.generate_fastq(
                cond,
                out_a,
                sample_id=f"s_{slug}_a",
                fetal_fraction=0.10,
                n_fragments=200,
                seed=77,
                chunk_size=200,
            )
            stats_b = gen.generate_fastq(
                cond,
                out_b,
                sample_id=f"s_{slug}_b",
                fetal_fraction=0.10,
                n_fragments=200,
                seed=77,
                chunk_size=200,
            )
            assert stats_a["num_fragments"] == 200
            assert stats_a["read_length"] == 150
            assert stats_a["paired_end"] is True
            assert stats_a["enable_latents"] is False
            assert stats_a["engine_version"] == "2.7.0"

            r1_a = _read_fastq_first_n(Path(stats_a["r1_path"]), 200)
            r1_b = _read_fastq_first_n(Path(stats_b["r1_path"]), 200)
            r2_a = _read_fastq_first_n(Path(stats_a["r2_path"]), 200)
            assert len(r1_a) == 200
            assert len(r2_a) == 200
            # Deterministic across runs with identical seed
            assert r1_a == r1_b
            for (h1, s1, p1, q1), (h2, s2, p2, q2) in zip(r1_a, r2_a):
                assert h1.startswith("@LH001:1:1101:")
                assert h1 == h2
                assert len(s1) == 150 and len(q1) == 150
                assert len(s2) == 150 and len(q2) == 150
                assert p1 == "+" and p2 == "+"

    def test_fetal_chr21_dosage_in_generated_fragments(self, gen):
        eu_res = gen.generate_fragments("euploid", fetal_fraction=0.20, n_fragments=20_000, seed=101)
        t21_res = gen.generate_fragments("Trisomy 21", fetal_fraction=0.20, n_fragments=20_000, seed=101)

        eu_chroms = np.asarray(eu_res["contigs"])
        t21_chroms = np.asarray(t21_res["contigs"])
        eu_21 = int(np.sum(eu_chroms == "21"))
        t21_21 = int(np.sum(t21_chroms == "21"))
        # At FF=0.20, chr21 rises by ~10% (1 + 0.5 * 0.20 = 1.10x).
        # Verify strictly higher count on T21 than euploid under sufficient depth.
        assert t21_21 > eu_21


class TestSampleRngAndWisecondorX:
    def test_sample_rng_determinism_and_uniqueness(self):
        s1 = derive_sample_seed(
            base_seed=DEFAULT_BASE_SEED,
            order_id="ord-1",
            line_item="li-1",
            sample_index=0,
            condition="Trisomy 21",
            sample_id="samp-1",
        )
        s2 = derive_sample_seed(
            base_seed=DEFAULT_BASE_SEED,
            order_id="ord-1",
            line_item="li-1",
            sample_index=0,
            condition="Trisomy 21",
            sample_id="samp-1",
        )
        s3 = derive_sample_seed(
            base_seed=DEFAULT_BASE_SEED,
            order_id="ord-1",
            line_item="li-1",
            sample_index=1,
            condition="Trisomy 21",
            sample_id="samp-2",
        )
        assert s1.derived_seed == s2.derived_seed
        assert s1.component_seeds == s2.component_seeds
        assert s1.derived_seed != s3.derived_seed

        cli_a = derive_cli_generate_seed(seed=123, condition="Trisomy 21")
        cli_b = derive_cli_generate_seed(seed=123, condition="Trisomy 21")
        assert cli_a.derived_seed == cli_b.derived_seed

        job = SimpleNamespace(
            order_id="ord-9",
            line_item_id="li-2",
            sample_index=3,
            sample_id="s-9",
            condition="Trisomy 18",
            job_id="job-9",
            seed_entropy=None,
            base_seed=DEFAULT_BASE_SEED,
            seed=DEFAULT_BASE_SEED,
        )
        spec_a = derive_sample_seed_for_spec(job)
        spec_b = derive_sample_seed_for_spec(job)
        assert spec_a.derived_seed == spec_b.derived_seed
        assert len(fresh_entropy()) >= 1

    def test_wisecondorx_parsers(self, tmp_path):
        stats_text = "\n".join(
            [
                "chr\tmedian\tmad\tzscore",
                "1\t0.01\t0.10\t0.12",
                "21\t0.15\t0.10\t6.45",
                "X\t0.00\t0.10\t-0.30",
            ]
        )
        parsed_stats = parse_statistics_text(stats_text)
        assert parsed_stats == {"1": 0.12, "21": 6.45, "X": -0.30}

        bed_text = "\n".join(
            [
                "chr\tstart\tend\tratio\tlog2\tzscore",
                "chr21\t0\t100000\t1.05\t0.07\t4.0",
                "chr21\t100000\t200000\t1.07\t0.10\t6.0",
                "chr1\t0\t100000\t1.00\t0.00\t0.5",
            ]
        )
        parsed_bed = parse_bins_bed_text(bed_text)
        assert parsed_bed["21"] == pytest.approx(5.0)
        assert parsed_bed["1"] == pytest.approx(0.5)

        out_id = tmp_path / "sample_wx"
        Path(f"{out_id}_statistics.txt").write_text(stats_text, encoding="utf-8")
        Path(f"{out_id}_bins.bed").write_text(bed_text, encoding="utf-8")
        assert parse_wisecondorx_zscores(out_id) == parsed_stats
