"""Fetal karyotype, sex, and copy-number expectations for cfDNA injection.

Reference scale
---------------
A coverage modifier is a multiplier on per-base sampling weight. The value
1.0 is diploid depth: two copies of an autosome, or two copies of X.
One copy is 0.5. That is a single X in a 46,XY fetus, a single Y, or one
allele left after a heterozygous deletion. Zero copies is 0.

The mother is modelled as 46,XX on this scale (X = 1, Y = 0, autosomes = 1).
A 46,XY fetus is X = 0.5 and Y = 0.5. Dividing two fetal modifiers gives
the fold change versus that sex baseline:

- 47,XXY versus 46,XY is X 1.0 / 0.5 = 2, and Y is unchanged.
- 47,XXY versus 46,XX is X 1.0 / 1.0 = 1, with Y present.
- 48,XXYY versus 46,XY is X 2 and Y 2.

Y PAR1 is treated as male-specific. PAR2 sits inside the Yq assembly gap
and is not sampled. Sharing PAR dosage with X is a known simplification.

Triploidy keeps integer copy numbers (69,XXX or 69,XXY). Every autosome
is 3 copies, so after within-sample normalisation the autosome profile is
flat. Read-depth NIPT cannot detect it. Raw injected factors for 69,XXY
versus diploid are X 1.0 and Y 0.5. The observable change versus 46,XY at
the same fetal fraction, after normalisation to the karyotype total, is
X ×4/3 and Y ×2/3 (2/69 over 1/46, and 1/69 over 1/46). 69,XXX versus
46,XX is a uniform 1.5x and stays flat after normalisation.

The mother is always 46,XX and is not modelled as a carrier. That
limitation covers spinal muscular atrophy (an affected fetus's mother is
almost always a carrier) and X-linked recessive disease.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Optional

FEMALE = "female"
MALE = "male"
FETAL_SEXES = (FEMALE, MALE)

HETEROZYGOUS = "heterozygous"
HOMOZYGOUS = "homozygous"
HEMIZYGOUS = "hemizygous"
COMPOUND_HETEROZYGOUS = "compound_heterozygous"

AUTOSOMES = [str(i) for i in range(1, 23)]
ALL_CHROMS = AUTOSOMES + ["X", "Y"]

# 1.0 on the modifier scale is this many copies.
REFERENCE_COPIES = 2.0

_EUPLOID_NAMES = {"euploid", "normal", "Euploid", "Euploid control"}

_SEX_TOKENS = {
    "X": (1, 0),
    "XX": (2, 0),
    "XY": (1, 1),
    "XXX": (3, 0),
    "XXY": (2, 1),
    "XYY": (1, 2),
    "XXYY": (2, 2),
}


def normalize_fetal_sex(value: Any) -> Optional[str]:
    """Return ``female`` or ``male``, or None when the value is empty."""
    if value is None:
        return None
    key = str(value).strip().lower().replace(" ", "")
    if key in {"", "none", "null", "auto", "default"}:
        return None
    if key in {"f", "xx", "female", "46,xx", "46xx"}:
        return FEMALE
    if key in {"m", "xy", "male", "46,xy", "46xy"}:
        return MALE
    return None


def require_fetal_sex(value: Any) -> str:
    sex = normalize_fetal_sex(value)
    if sex is None:
        raise ValueError("fetal_sex must be 'female' or 'male'")
    return sex


def _chrom(value: Any) -> str:
    return str(value or "").replace("chr", "")


def _enum_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    return value.value if hasattr(value, "value") else str(value)


def _inheritance(condition: Any) -> Optional[str]:
    return _enum_value(getattr(condition, "inheritance", None))


def _alteration_type(alt: Any) -> str:
    return _enum_value(getattr(alt, "type", None)) or ""


def _karyotype_text(condition: Any) -> Optional[str]:
    """Karyotype string, or None for mocks and unset configs."""
    raw = getattr(condition, "karyotype", None)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def sex_of_copies(copies: dict[str, int]) -> str:
    return MALE if int(copies.get("Y", 0)) > 0 else FEMALE


def autosome_ploidy(copies: dict[str, int]) -> int:
    vals = [int(copies[c]) for c in AUTOSOMES]
    return int(Counter(vals).most_common(1)[0][0])


def baseline_copies(sex: str, ploidy: int = 2) -> dict[str, int]:
    """Euploid (or ploidy-matched) copy numbers for one sex.

    Diploid female is 46,XX. Diploid male is 46,XY. Triploid female is
    69,XXX. Triploid male is 69,XXY (two X, one Y), not a half-copy model.
    """
    sex = require_fetal_sex(sex)
    ploidy = int(ploidy)
    copies = {c: ploidy for c in AUTOSOMES}
    if ploidy >= 3:
        if sex == FEMALE:
            copies["X"] = ploidy
            copies["Y"] = 0
        else:
            copies["X"] = ploidy - 1
            copies["Y"] = 1
        return copies
    if sex == FEMALE:
        copies["X"] = 2
        copies["Y"] = 0
    else:
        copies["X"] = 1
        copies["Y"] = 1
    return copies


def sex_locked(copies: dict[str, int]) -> bool:
    """True when the sex chromosomes are the condition, not just the sex.

    47,XX,+21 is unlocked: asking for a male fetus keeps the extra 21 and
    switches XX to XY. 47,XXY is locked: the sex chromosomes are the
    aneuploidy, so a female request is rejected.
    """
    sex = sex_of_copies(copies)
    base = baseline_copies(sex, autosome_ploidy(copies))
    return int(copies["X"]) != int(base["X"]) or int(copies["Y"]) != int(base["Y"])


def parse_karyotype(text: str) -> dict[str, int]:
    """Parse the ISCN-like strings used in this catalogue.

    Supported forms: 46,XX; 46,XY; 45,X; 47,XXX; 47,XXY; 47,XYY; 48,XXYY;
    47,XX,+21; 47,XY,+18; 69,XXX; 69,XXY; 69,XYY.
    """
    raw = str(text).strip().replace(" ", "")
    parts = [p for p in raw.split(",") if p]
    if len(parts) < 2:
        raise ValueError(f"Cannot parse karyotype {text!r}")
    try:
        count = int(parts[0])
    except ValueError as exc:
        raise ValueError(f"Cannot parse karyotype {text!r}") from exc
    sex_token = parts[1].upper()
    if sex_token not in _SEX_TOKENS:
        raise ValueError(f"Unknown sex chromosomes in karyotype {text!r}")
    ploidy = count // 23 if count >= 69 and count % 23 == 0 else 2
    copies = {c: ploidy for c in AUTOSOMES}
    xn, yn = _SEX_TOKENS[sex_token]
    copies["X"] = xn
    copies["Y"] = yn
    for extra in parts[2:]:
        sign = extra[0]
        if sign not in "+-":
            raise ValueError(f"Cannot parse karyotype token {extra!r} in {text!r}")
        chrom = _chrom(extra[1:])
        if chrom not in copies and chrom not in {"X", "Y"}:
            raise ValueError(f"Unknown chromosome {chrom!r} in karyotype {text!r}")
        delta = 1 if sign == "+" else -1
        copies[chrom] = int(copies.get(chrom, ploidy)) + delta
    for chrom, n in copies.items():
        if n < 0 or n > 4:
            raise ValueError(f"Karyotype {text!r} gives {chrom}={n}")
    return copies


def default_fetal_sex(condition: Any) -> str:
    """Sex used when the caller does not pass one.

    Explicit ``default_fetal_sex`` wins, then the karyotype's own sex.
    X-linked recessive conditions default to an affected male. Everything
    else defaults to female, which is the historical catalogue (no Y
    signal) and is a deliberate change for euploid samples: they no longer
    draw a Y chromosome unless ``fetal_sex`` is male.
    """
    explicit = normalize_fetal_sex(getattr(condition, "default_fetal_sex", None))
    if explicit:
        return explicit
    karyotype = _karyotype_text(condition)
    if karyotype:
        return sex_of_copies(parse_karyotype(karyotype))
    if _inheritance(condition) == "x_linked_recessive":
        return MALE
    return FEMALE


def supported_fetal_sexes(condition: Any) -> tuple[str, ...]:
    karyotype = _karyotype_text(condition)
    if not karyotype:
        return FETAL_SEXES
    copies = parse_karyotype(karyotype)
    if sex_locked(copies):
        return (sex_of_copies(copies),)
    return FETAL_SEXES


def resolve_fetal_sex(condition: Any, fetal_sex: Any = None) -> str:
    if fetal_sex is not None and str(fetal_sex).strip() != "":
        sex = normalize_fetal_sex(fetal_sex)
        if sex is None:
            raise ValueError(f"fetal_sex must be 'female' or 'male', got {fetal_sex!r}")
        karyotype = _karyotype_text(condition)
        if karyotype:
            copies = parse_karyotype(karyotype)
            if sex_of_copies(copies) != sex and sex_locked(copies):
                raise ValueError(
                    f"{getattr(condition, 'name', 'condition')} is {karyotype} "
                    f"({sex_of_copies(copies)}). fetal_sex={sex!r} would change "
                    "the sex-chromosome complement."
                )
        return sex
    return default_fetal_sex(condition)


def _chromosome_alterations(condition: Any) -> list[Any]:
    return [
        alt
        for alt in getattr(condition, "alterations", []) or []
        if _alteration_type(alt) == "chromosome_copy"
    ]


def _assert_alts_match_karyotype(condition: Any, copies: dict[str, int]) -> None:
    for alt in _chromosome_alterations(condition):
        chrom = _chrom(getattr(alt, "chromosome", None))
        if not chrom or alt.copy_number is None:
            continue
        expected = int(copies[chrom])
        if int(alt.copy_number) != expected:
            raise ValueError(
                f"{getattr(condition, 'name', 'condition')}: {chrom} copy "
                f"{alt.copy_number} does not match karyotype "
                f"{condition.karyotype} ({expected})"
            )


def fetal_copy_numbers(condition: Any, fetal_sex: Any = None) -> dict[str, int]:
    """Absolute fetal copy number per chromosome."""
    sex = resolve_fetal_sex(condition, fetal_sex)
    karyotype = _karyotype_text(condition)
    if karyotype:
        copies = parse_karyotype(karyotype)
        if sex_of_copies(copies) == sex:
            _assert_alts_match_karyotype(condition, copies)
        else:
            base = baseline_copies(sex, autosome_ploidy(copies))
            copies["X"] = base["X"]
            copies["Y"] = base["Y"]
        return copies
    copies = baseline_copies(sex, 2)
    for alt in _chromosome_alterations(condition):
        chrom = _chrom(getattr(alt, "chromosome", None))
        if chrom and alt.copy_number is not None:
            copies[chrom] = int(alt.copy_number)
    return copies


def copy_factor(copy_number: int) -> float:
    return float(copy_number) / REFERENCE_COPIES


def maternal_copies() -> dict[str, int]:
    """The mother is 46,XX. A carrier mother is not modelled."""
    return baseline_copies(FEMALE, 2)


def infer_zygosity(condition: Any, sex: str, chrom: str) -> str:
    """Zygosity of a fetal dosage or point allele.

    Autosomal events default to heterozygous. That is pinned: SMA sets
    ``homozygous`` because the affected fetus has no SMN1, and
    alpha-thalassemia stays heterozygous (one allele, both HBA genes in
    cis). X-linked events are hemizygous in a male and heterozygous in a
    female unless the config says otherwise. Compound heterozygous is
    treated as one allele for coverage and for the point-variant fraction.
    """
    explicit = getattr(condition, "zygosity", None)
    if explicit:
        return str(explicit)
    if chrom == "X" and (
        _inheritance(condition) in {"x_linked_recessive", "x_linked_dominant"}
        or _has_x_structural(condition)
    ):
        return HEMIZYGOUS if sex == MALE else HETEROZYGOUS
    # A male has one X, so an FMR1 expansion is on every fetal X read.
    # Fragile X has no inheritance tag and still defaults to female.
    if (
        chrom == "X"
        and sex == MALE
        and _enum_value(getattr(condition, "category", None)) == "repeat_expansion"
    ):
        return HEMIZYGOUS
    return HETEROZYGOUS


def _has_x_structural(condition: Any) -> bool:
    for alt in getattr(condition, "alterations", []) or []:
        if _alteration_type(alt) not in {"deletion", "duplication"}:
            continue
        region = getattr(alt, "region", None)
        if region is not None and _chrom(region.chromosome) == "X":
            return True
    return False


def _structural_alterations(condition: Any) -> list[Any]:
    found = []
    for alt in getattr(condition, "alterations", []) or []:
        if _alteration_type(alt) not in {"deletion", "duplication"}:
            continue
        if getattr(alt, "region", None) is None:
            continue
        found.append(alt)
    return found


def _alt_remaining_copies(condition: Any, alt: Any, sex: str) -> int:
    """Copies left in this alteration, not the first interval on the chromosome."""
    chrom = _chrom(alt.region.chromosome)
    zygosity = infer_zygosity(condition, sex, chrom)
    fetal_copies = fetal_copy_numbers(condition, sex)[chrom]
    kind = _alteration_type(alt)
    if kind == "duplication":
        added = 2 if zygosity == HOMOZYGOUS else 1
        return int(fetal_copies) + added
    if alt.copy_number is not None:
        return int(alt.copy_number)
    if zygosity in {HOMOZYGOUS, HEMIZYGOUS}:
        return 0
    return max(int(fetal_copies) - 1, 0)


def region_copy_factor(condition: Any, chrom: str, fetal_sex: Any = None) -> Optional[float]:
    """Reference-scale factor inside a deletion or duplication on ``chrom``.

    None when this condition does not change that chromosome's regions.
    Each interval has its own factor. A single chromosome factor is returned
    only when every interval on that chromosome agrees. Two intervals that
    imply different remaining copy numbers raise.
    """
    chrom = _chrom(chrom)
    sex = resolve_fetal_sex(condition, fetal_sex)
    alts = [
        alt
        for alt in _structural_alterations(condition)
        if _chrom(alt.region.chromosome) == chrom
    ]
    if not alts:
        return None
    factors = [copy_factor(_alt_remaining_copies(condition, alt, sex)) for alt in alts]
    if len(set(factors)) > 1:
        raise ValueError(
            f"{getattr(condition, 'name', 'condition')} has {len(alts)} structural "
            f"intervals on {chrom} with different copy factors {factors}"
        )
    return float(factors[0])


def region_overlays(
    condition: Any, fetal_sex: Any = None
) -> list[tuple[str, int, int, float]]:
    """``(chrom, start, end, factor)`` for each structural interval."""
    sex = resolve_fetal_sex(condition, fetal_sex)
    rows = []
    for alt in _structural_alterations(condition):
        chrom = _chrom(alt.region.chromosome)
        factor = copy_factor(_alt_remaining_copies(condition, alt, sex))
        rows.append((chrom, int(alt.region.start), int(alt.region.end), float(factor)))
    return rows


def chromosome_factor(condition: Any, chrom: str, fetal_sex: Any = None) -> float:
    copies = fetal_copy_numbers(condition, fetal_sex)
    return copy_factor(copies[_chrom(chrom)])


def maternal_chromosome_factor(chrom: str) -> float:
    return copy_factor(maternal_copies()[_chrom(chrom)])


def primary_chromosome(condition: Any) -> Optional[str]:
    """Chromosome whose dosage the protocol scores, when there is one."""
    affected = getattr(condition, "affected_chromosome", None)
    if affected:
        return _chrom(affected)
    sex = default_fetal_sex(condition)
    copies = fetal_copy_numbers(condition, sex)
    base = baseline_copies(sex, autosome_ploidy(copies))
    for chrom in ALL_CHROMS:
        if int(copies[chrom]) != int(base[chrom]):
            return chrom
    for alt in _structural_alterations(condition):
        return _chrom(alt.region.chromosome)
    return None


def primary_fetal_factor(condition: Any, fetal_sex: Any = None) -> Optional[float]:
    """Fetal modifier on the primary chromosome, regional factor if any."""
    chrom = primary_chromosome(condition)
    if chrom is None:
        return None
    sex = resolve_fetal_sex(condition, fetal_sex)
    regional = region_copy_factor(condition, chrom, sex)
    if regional is not None:
        return float(regional)
    return chromosome_factor(condition, chrom, sex)


def expected_mixed_dosage(
    condition: Any,
    fetal_fraction: float,
    chrom: str,
    fetal_sex: Any = None,
) -> float:
    """Per-base mixed depth versus diploid: ``(1-FF)*maternal + FF*fetal``.

    This is not the fragment share after the locus sampler renormalises.
    Male fetal weights drop half of X and keep only half a Y. X is longer
    than Y, so the fetal weight sum falls and autosomes take about 2% more
    of the fetal fragment share before they are mixed with the mother.
    Compare per-base dosage to this function. Compare sampled bin fractions
    to the renormalised weight vector.
    """
    sex = resolve_fetal_sex(condition, fetal_sex)
    regional = region_copy_factor(condition, chrom, sex)
    fetal = regional if regional is not None else chromosome_factor(condition, chrom, sex)
    maternal = maternal_chromosome_factor(chrom)
    ff = float(fetal_fraction)
    return (1.0 - ff) * maternal + ff * float(fetal)


def ratio_versus_sex_baseline(condition: Any, chrom: str, fetal_sex: Any = None) -> Optional[float]:
    """Fetal modifier divided by the euploid modifier for the same sex.

    This is the fold change the task quotes (XXY versus XY is X 2.0).
    Returns None when the baseline is 0 (Y in a female).
    """
    sex = resolve_fetal_sex(condition, fetal_sex)
    chrom = _chrom(chrom)
    regional = region_copy_factor(condition, chrom, sex)
    fetal = regional if regional is not None else chromosome_factor(condition, chrom, sex)
    ploidy = autosome_ploidy(fetal_copy_numbers(condition, sex))
    base = copy_factor(baseline_copies(sex, ploidy)[chrom])
    if base <= 0:
        return None
    return float(fetal) / base


def _variant_chrom(condition: Any) -> str:
    for alt in getattr(condition, "alterations", []) or []:
        variant = getattr(alt, "variant", None)
        if variant is not None and getattr(variant, "chromosome", None):
            return _chrom(variant.chromosome)
        region = getattr(alt, "region", None)
        if region is not None and getattr(region, "chromosome", None):
            return _chrom(region.chromosome)
    genes = []
    spec = getattr(condition, "repeat_specification", None)
    if spec is not None and getattr(spec, "gene", None):
        genes.append(spec.gene)
    for alt in getattr(condition, "alterations", []) or []:
        repeat = getattr(alt, "repeat", None)
        if repeat is not None and getattr(repeat, "gene", None):
            genes.append(repeat.gene)
    for variant in getattr(condition, "common_variants", []) or []:
        gene = getattr(variant, "gene", None)
        if gene:
            genes.append(gene)
    gene = getattr(condition, "gene", None)
    if gene:
        genes.append(gene)
    for gene in genes:
        try:
            from cfdna_gen.domains.nipt.variant_injector import get_gene_region

            chrom, _, _ = get_gene_region(gene)
        except (ValueError, ImportError):
            continue
        if chrom:
            return _chrom(chrom)
    return ""


def fetal_alt_fraction(condition: Any, fetal_sex: Any = None) -> float:
    """Fraction of fetal reads at a point site that carry the ALT allele.

    Heterozygous and compound heterozygous are 0.5. Hemizygous and
    homozygous are 1.0. Autosomal sites stay at 0.5 unless zygosity is set.
    """
    sex = resolve_fetal_sex(condition, fetal_sex)
    chrom = _variant_chrom(condition)
    zygosity = infer_zygosity(condition, sex, chrom)
    if zygosity in {HOMOZYGOUS, HEMIZYGOUS}:
        return 1.0
    return 0.5


def locus_copy_pair(condition: Any, chrom: str, fetal_sex: Any = None) -> tuple[float, float]:
    """``(fetal_copies, maternal_copies)`` at one chromosome.

    A regional deletion or duplication replaces the chromosome count with
    the copies left in that interval when every interval on the chromosome
    agrees. An unknown chromosome stays diploid (2 and 2).
    """
    chrom = _chrom(chrom)
    if chrom not in ALL_CHROMS:
        return (REFERENCE_COPIES, REFERENCE_COPIES)
    sex = resolve_fetal_sex(condition, fetal_sex)
    regional = region_copy_factor(condition, chrom, sex)
    if regional is not None:
        fetal = float(regional) * REFERENCE_COPIES
    else:
        fetal = float(fetal_copy_numbers(condition, sex)[chrom])
    maternal = float(maternal_copies()[chrom])
    return fetal, maternal


def locus_fetal_share(
    fetal_copies: float,
    maternal_copies: float,
    fetal_fraction: float,
) -> float:
    """Fraction of reads at a locus that come from the fetus.

    ``FF * fetal_copies / (FF * fetal_copies + (1-FF) * maternal_copies)``.
    Autosomal sites (2 and 2) return FF. A hemizygous male X against a
    non-carrier 46,XX mother returns ``FF / (2 - FF)`` (0.0526 at FF 0.10).
    """
    ff = float(fetal_fraction)
    fetal = float(fetal_copies)
    maternal = float(maternal_copies)
    denom = ff * fetal + (1.0 - ff) * maternal
    if denom <= 0.0:
        return 0.0
    return (ff * fetal) / denom


def expected_locus_vaf(condition: Any, fetal_fraction: float, fetal_sex: Any = None) -> float:
    """VAF at a point site: locus fetal share times the fetal ALT fraction.

    Autosomal heterozygous stays ``0.5 * FF``. Hemizygous male X is
    ``FF / (2 - FF)``, not FF.
    """
    sex = resolve_fetal_sex(condition, fetal_sex)
    chrom = _variant_chrom(condition)
    fetal_copies, maternal_copies_n = locus_copy_pair(condition, chrom, sex)
    share = locus_fetal_share(fetal_copies, maternal_copies_n, fetal_fraction)
    return share * fetal_alt_fraction(condition, sex)


def _has_methylation(condition: Any) -> bool:
    return any(
        _alteration_type(alt) == "methylation"
        for alt in getattr(condition, "alterations", []) or []
    )


def _has_cnv(condition: Any) -> bool:
    if _chromosome_alterations(condition) or _structural_alterations(condition):
        return True
    return False


def _is_triploid(condition: Any) -> bool:
    karyotype = _karyotype_text(condition) or ""
    if karyotype.startswith("69"):
        return True
    return "triploid" in str(getattr(condition, "name", "")).lower()


@dataclass(frozen=True)
class SignalCapability:
    generatable: bool
    depth_detectable: bool
    methylation_modelled: bool
    signal_note: str
    default_fetal_sex: str


def condition_capabilities(condition: Any) -> SignalCapability:
    """What this catalogue entry can actually put into a FASTQ."""
    note = str(getattr(condition, "signal_note", None) or "").strip()
    category = _enum_value(getattr(condition, "category", None)) or ""
    explicit_gen = getattr(condition, "generatable", None)
    explicit_depth = getattr(condition, "depth_detectable", None)
    sex = default_fetal_sex(condition)
    methyl = _has_methylation(condition)

    def _flag(explicit: Any, default: bool) -> bool:
        return default if explicit is None else bool(explicit)

    if category == "imprinting" and not _has_cnv(condition):
        if not note:
            note = (
                "Methylation and uniparental disomy are not modelled. "
                "This condition cannot be generated as a depth or sequence signal."
            )
        return SignalCapability(
            _flag(explicit_gen, False),
            _flag(explicit_depth, False),
            False,
            note,
            sex,
        )
    if category == "repeat_expansion":
        if not note:
            note = (
                "The repeat is injected. Methylation is not modelled, "
                "and read depth is unchanged."
            )
        return SignalCapability(
            _flag(explicit_gen, True),
            _flag(explicit_depth, False),
            False,
            note,
            sex,
        )
    if _is_triploid(condition):
        if not note:
            note = (
                "Read-depth NIPT cannot detect triploidy. Every autosome "
                "is scaled together, so the relative profile is flat."
            )
        return SignalCapability(
            _flag(explicit_gen, True),
            _flag(explicit_depth, False),
            False,
            note,
            sex,
        )
    if methyl and "methylation" not in note.lower():
        extra = "A methylation alteration is listed and is not modelled. The copy-number change is injected."
        note = f"{note} {extra}".strip()
    if category == "monogenic" and not _has_cnv(condition):
        if not note:
            note = "Point variant only. Genome-wide depth stays at the fetal sex baseline."
        return SignalCapability(
            _flag(explicit_gen, True),
            _flag(explicit_depth, False),
            False,
            note,
            sex,
        )
    return SignalCapability(
        _flag(explicit_gen, True),
        _flag(explicit_depth, True),
        False,
        note,
        sex,
    )


def assert_generatable(condition_name: str) -> None:
    """Reject catalogue entries that have no sequence or depth to emit."""
    if condition_name in _EUPLOID_NAMES:
        return
    from cfdna_gen.domains.nipt.conditions.registry import load_condition_registry

    condition = load_condition_registry().get(condition_name)
    if condition is None:
        return
    cap = condition_capabilities(condition)
    if not cap.generatable:
        raise ValueError(f"{condition.name} cannot be generated. {cap.signal_note}")


def iter_conditions(conditions: Iterable[Any]) -> Iterable[Any]:
    return conditions
