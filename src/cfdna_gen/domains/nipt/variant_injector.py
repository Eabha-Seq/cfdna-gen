"""
Variant injector for monogenic conditions in NIPT synthetic data.

Injects variants (SNVs, small indels) into positioned cfDNA fragments
for conditions like Cystic Fibrosis, Sickle Cell Disease, etc.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from loguru import logger


@dataclass
class PositionedFragment:
    """
    A cfDNA fragment with genomic position and sequence.

    Attributes:
        sequence: The nucleotide sequence (A, C, G, T)
        chromosome: Chromosome name (e.g., "1", "21", "X")
        position: 0-based start position on the chromosome
        strand: "+" for forward, "-" for reverse
        length: Fragment length in base pairs
        gc_content: GC content of the sequence (0-1)
        is_fetal: Whether this fragment is of fetal origin
        bin_idx: Index of the 1MB genomic bin this fragment falls into
        variant_info: Optional variant information for monogenic conditions
    """

    sequence: str
    chromosome: str
    position: int
    strand: str
    length: int
    gc_content: float
    is_fetal: bool
    bin_idx: int = -1
    variant_info: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.length == 0:
            self.length = len(self.sequence)
        if self.gc_content == 0.0 and self.sequence:
            gc_count = self.sequence.count("G") + self.sequence.count("C")
            self.gc_content = gc_count / len(self.sequence) if self.sequence else 0.0


@dataclass
class VariantDefinition:
    """
    Definition of a genetic variant for injection.

    Attributes:
        gene: Gene name (e.g., "CFTR", "HBB")
        chromosome: Chromosome (e.g., "7", "11")
        position: 1-based catalog/YAML/ClinVar coordinate when loaded from
            the condition registry. Convert with ``catalog_pos0`` before
            fasta or sequence indexing. Isolated injector tests may pass a
            0-based fixture.
        ref: Reference allele
        alt: Alternate allele
        name: Variant name (e.g., "F508del", "E6V")
        consequence: Functional consequence
    """
    gene: str
    chromosome: str
    position: int
    ref: str
    alt: str
    name: str = ""
    consequence: str = ""

    @property
    def is_snv(self) -> bool:
        """True if single nucleotide variant."""
        return len(self.ref) == 1 and len(self.alt) == 1

    @property
    def is_deletion(self) -> bool:
        """True if deletion."""
        return len(self.ref) > len(self.alt)

    @property
    def is_insertion(self) -> bool:
        """True if insertion."""
        return len(self.ref) < len(self.alt)


# Common pathogenic variants for NIPT-relevant conditions (GRCh38)
COMMON_VARIANTS = {
    # Cystic Fibrosis (CFTR gene, chr7)
    "CF_F508del": VariantDefinition(
        gene="CFTR", chromosome="7", position=117559592,
        ref="CTT", alt="", name="F508del", consequence="Frameshift deletion"
    ),
    "CF_G542X": VariantDefinition(
        gene="CFTR", chromosome="7", position=117587781,
        ref="G", alt="T", name="G542X", consequence="Nonsense"
    ),
    "CF_G551D": VariantDefinition(
        gene="CFTR", chromosome="7", position=117587806,
        ref="G", alt="A", name="G551D", consequence="Missense"
    ),

    # Sickle Cell Disease (HBB gene, chr11)
    "SCD_E6V": VariantDefinition(
        gene="HBB", chromosome="11", position=5227002,
        ref="T", alt="A", name="E6V (HbS)", consequence="Missense"
    ),

    # Beta Thalassemia (HBB gene, chr11)
    "BThal_IVS1-5": VariantDefinition(
        gene="HBB", chromosome="11", position=5226773,
        ref="G", alt="A", name="IVS1-5", consequence="Splice site"
    ),
    "BThal_IVS1-110": VariantDefinition(
        gene="HBB", chromosome="11", position=5226668,
        ref="G", alt="A", name="IVS1-110", consequence="Splice site"
    ),

    # Alpha Thalassemia (HBA1/HBA2 genes, chr16)
    "AThal_SEA": VariantDefinition(
        gene="HBA1/HBA2", chromosome="16", position=172876,
        ref="", alt="", name="SEA deletion", consequence="Large deletion"
    ),

    # Tay-Sachs Disease (HEXA gene, chr15)
    "TSD_1278insTATC": VariantDefinition(
        gene="HEXA", chromosome="15", position=72346580,
        ref="", alt="TATC", name="1278insTATC", consequence="Frameshift insertion"
    ),

    # Spinal Muscular Atrophy (SMN1 gene, chr5)
    "SMA_exon7del": VariantDefinition(
        gene="SMN1", chromosome="5", position=70951951,
        ref="", alt="", name="Exon 7 deletion", consequence="Exon deletion"
    ),

    # Duchenne Muscular Dystrophy (DMD gene, chrX)
    "DMD_exon45del": VariantDefinition(
        gene="DMD", chromosome="X", position=31792966,
        ref="", alt="", name="Exon 45 deletion", consequence="Exon deletion"
    ),

    # PKU - Phenylketonuria (PAH gene, chr12)
    "PKU_R408W": VariantDefinition(
        gene="PAH", chromosome="12", position=102840507,
        ref="C", alt="T", name="R408W", consequence="Missense"
    ),

    # Hemophilia A (F8 gene, chrX)
    "HemA_intron22inv": VariantDefinition(
        gene="F8", chromosome="X", position=154898914,
        ref="", alt="", name="Intron 22 inversion", consequence="Inversion"
    ),

    # Fragile X (FMR1 gene, chrX)
    "FXS_CGGexp": VariantDefinition(
        gene="FMR1", chromosome="X", position=147912050,
        ref="CGG", alt="CGG" * 200, name="CGG expansion", consequence="Repeat expansion"
    ),

    # Huntington Disease (HTT gene, chr4)
    "HD_CAGexp": VariantDefinition(
        gene="HTT", chromosome="4", position=3074877,
        ref="CAG", alt="CAG" * 40, name="CAG expansion", consequence="Repeat expansion"
    ),

    # Myotonic Dystrophy Type 1 (DMPK gene, chr19)
    "DM1_CTGexp": VariantDefinition(
        gene="DMPK", chromosome="19", position=45770205,
        ref="CTG", alt="CTG" * 80, name="CTG expansion", consequence="Repeat expansion"
    ),

    # Spinocerebellar Ataxia Type 1 (ATXN1 gene, chr6)
    "SCA1_CAGexp": VariantDefinition(
        gene="ATXN1", chromosome="6", position=16327633,
        ref="CAG", alt="CAG" * 55, name="CAG expansion", consequence="Repeat expansion"
    ),

    # Achondroplasia (FGFR3 gene, chr4)
    "ACHON_G380R": VariantDefinition(
        gene="FGFR3", chromosome="4", position=1803568,
        ref="G", alt="A", name="G380R", consequence="Missense"
    ),

    # Neurofibromatosis type 1 (NF1 gene, chr17)
    "NF1_R1947X": VariantDefinition(
        gene="NF1", chromosome="17", position=29652774,
        ref="C", alt="T", name="R1947X", consequence="Nonsense"
    ),

    # Noonan Syndrome (PTPN11 gene, chr12)
    "NOONAN_N308D": VariantDefinition(
        gene="PTPN11", chromosome="12", position=60862506,
        ref="A", alt="G", name="N308D", consequence="Missense"
    ),

    # Marfan Syndrome (FBN1 gene, chr15)
    "MARFAN_C1039Y": VariantDefinition(
        gene="FBN1", chromosome="15", position=48740485,
        ref="T", alt="G", name="C1039Y", consequence="Missense"
    ),

    # Rett Syndrome (MECP2 gene, chrX)
    "RETT_R168X": VariantDefinition(
        gene="MECP2", chromosome="X", position=154030717,
        ref="C", alt="T", name="R168X", consequence="Nonsense"
    ),

    # CHARGE Syndrome (CHD7 gene, chr8)
    "CHARGE_R2319X": VariantDefinition(
        gene="CHD7", chromosome="8", position=61754723,
        ref="C", alt="T", name="R2319X", consequence="Nonsense"
    ),

    # Gaucher Disease (GBA gene, chr1)
    "GAUCHER_N370S": VariantDefinition(
        gene="GBA", chromosome="1", position=155237071,
        ref="A", alt="G", name="N370S", consequence="Missense"
    ),

    # Canavan Disease (ASPA gene, chr17)
    "CANAVAN_E285A": VariantDefinition(
        gene="ASPA", chromosome="17", position=50825342,
        ref="A", alt="C", name="E285A", consequence="Missense"
    ),

    # Tuberous Sclerosis (TSC2 gene, chr16 — fixed from legacy TSC1/chr9 typo)
    "TSC_R692X": VariantDefinition(
        gene="TSC2", chromosome="16", position=2098067,
        ref="C", alt="T", name="R692X", consequence="Nonsense"
    ),

    # Smith-Lemli-Opitz (DHCR7 gene, chr11)
    "SLO_IVS8": VariantDefinition(
        gene="DHCR7", chromosome="11", position=71145407,
        ref="G", alt="C", name="IVS8-1G>C", consequence="Splice site"
    ),

    # Cornelia de Lange (NIPBL gene, chr5)
    "CDL_R2298H": VariantDefinition(
        gene="NIPBL", chromosome="5", position=36964615,
        ref="C", alt="T", name="R2298H", consequence="Missense"
    ),

    # Treacher Collins (TCOF1 gene, chr5)
    "TC_R549X": VariantDefinition(
        gene="TCOF1", chromosome="5", position=149737196,
        ref="C", alt="T", name="R549X", consequence="Nonsense"
    ),

    # Bloom Syndrome (BLM gene, chr15)
    "BLOOM_blmAsh": VariantDefinition(
        gene="BLM", chromosome="15", position=90770359,
        ref="TACATTC", alt="T", name="blmAsh", consequence="Frameshift deletion"
    ),

    # Niemann-Pick type C (NPC1 gene, chr18)
    "NPC_I1061T": VariantDefinition(
        gene="NPC1", chromosome="18", position=71074215,
        ref="T", alt="C", name="I1061T", consequence="Missense"
    ),

    # Fanconi Anemia (FANCA gene, chr16)
    "FA_IVS4": VariantDefinition(
        gene="FANCA", chromosome="16", position=89831457,
        ref="C", alt="T", name="IVS4+4A>T", consequence="Splice site"
    ),

    # Mucopolysaccharidosis I (IDUA gene, chr4)
    "MPS1_W402X": VariantDefinition(
        gene="IDUA", chromosome="4", position=991726,
        ref="G", alt="A", name="W402X", consequence="Nonsense"
    ),

    # Alport Syndrome (COL4A5 gene, chrX)
    "ALPORT_G325R": VariantDefinition(
        gene="COL4A5", chromosome="X", position=108575117,
        ref="G", alt="A", name="G325R", consequence="Missense"
    ),

    # Polycystic Kidney Disease (PKHD1 gene, chr6)
    "ARPKD_T36M": VariantDefinition(
        gene="PKHD1", chromosome="6", position=50894466,
        ref="C", alt="T", name="T36M", consequence="Missense"
    ),

    # --- Phase 4a: Skeletal/RAS/Connective/Neuro ---

    # Pfeiffer Syndrome (FGFR1 gene, chr8)
    "PFEIFFER_R661X": VariantDefinition(
        gene="FGFR1", chromosome="8", position=38414626,
        ref="G", alt="A", name="R661X", consequence="Nonsense"
    ),

    # Thanatophoric Dysplasia (FGFR3 gene, chr4)
    "THANA_R248C": VariantDefinition(
        gene="FGFR3", chromosome="4", position=1801837,
        ref="C", alt="T", name="R248C", consequence="Missense"
    ),
    "THANA_S249C": VariantDefinition(
        gene="FGFR3", chromosome="4", position=1801841,
        ref="C", alt="G", name="S249C", consequence="Missense"
    ),

    # Hypochondroplasia (FGFR3 gene, chr4)
    "HYPOCHON_N540K": VariantDefinition(
        gene="FGFR3", chromosome="4", position=1803568,
        ref="G", alt="T", name="N540K", consequence="Missense"
    ),

    # Osteogenesis Imperfecta (COL1A1 gene, chr17)
    "OI1_splice": VariantDefinition(
        gene="COL1A1", chromosome="17", position=50197569,
        ref="C", alt="T", name="splice_donor", consequence="Splice site"
    ),

    # Osteogenesis Imperfecta (COL1A2 gene, chr7)
    "OI2_splice": VariantDefinition(
        gene="COL1A2", chromosome="7", position=94413081,
        ref="T", alt="C", name="splice_donor", consequence="Splice site"
    ),

    # Costello Syndrome (HRAS gene, chr11)
    "COSTELLO_G13D": VariantDefinition(
        gene="HRAS", chromosome="11", position=534285,
        ref="C", alt="T", name="G13D", consequence="Missense"
    ),

    # Noonan Syndrome Y279C (PTPN11 gene, chr12)
    "NOONAN_Y279C": VariantDefinition(
        gene="PTPN11", chromosome="12", position=112488857,
        ref="A", alt="G", name="Y279C", consequence="Missense"
    ),

    # Noonan Syndrome RAF1 (RAF1 gene, chr3)
    "NOONAN_RAF1_S257L": VariantDefinition(
        gene="RAF1", chromosome="3", position=12625100,
        ref="C", alt="T", name="S257L", consequence="Missense"
    ),

    # CFC Syndrome (BRAF gene, chr7)
    "CFC_Q257R": VariantDefinition(
        gene="BRAF", chromosome="7", position=140801411,
        ref="T", alt="C", name="Q257R", consequence="Missense"
    ),

    # Noonan Syndrome KRAS (KRAS gene, chr12)
    "NOONAN_KRAS_G12C": VariantDefinition(
        gene="KRAS", chromosome="12", position=25245350,
        ref="C", alt="A", name="G12C", consequence="Missense"
    ),

    # Stickler Syndrome (COL2A1 gene, chr12)
    "STICKLER_G504S": VariantDefinition(
        gene="COL2A1", chromosome="12", position=47972972,
        ref="C", alt="T", name="G504S", consequence="Missense"
    ),

    # DYRK1A-related ID (DYRK1A gene, chr21)
    "DYRK1A_R255X": VariantDefinition(
        gene="DYRK1A", chromosome="21", position=37769563,
        ref="G", alt="A", name="R255X", consequence="Nonsense"
    ),

    # Coffin-Siris Syndrome (ARID1B gene, chr6)
    "ARID1B_R1990X": VariantDefinition(
        gene="ARID1B", chromosome="6", position=157150039,
        ref="G", alt="A", name="R1990X", consequence="Nonsense"
    ),

    # KAT6A Syndrome (KAT6A gene, chr8)
    "KAT6A_R1129X": VariantDefinition(
        gene="KAT6A", chromosome="8", position=41794927,
        ref="G", alt="A", name="R1129X", consequence="Nonsense"
    ),

    # Dravet Syndrome (SCN1A gene, chr2)
    "DRAVET_F1846L": VariantDefinition(
        gene="SCN1A", chromosome="2", position=166012946,
        ref="A", alt="G", name="F1846L", consequence="Missense"
    ),

    # Marfan Syndrome C1770Y (FBN1 gene, chr15)
    "MARFAN_C1770Y": VariantDefinition(
        gene="FBN1", chromosome="15", position=48465541,
        ref="C", alt="T", name="C1770Y", consequence="Missense"
    ),

    # --- Phase 4b: Treatable Conditions ---

    # Pompe Disease (GAA gene, chr17)
    "POMPE_E176RfsX45": VariantDefinition(
        gene="GAA", chromosome="17", position=80101535,
        ref="AT", alt="A", name="E176RfsX45", consequence="Frameshift deletion"
    ),

    # Adrenoleukodystrophy (ABCD1 gene, chrX)
    "ALD_Q472RfsX83": VariantDefinition(
        gene="ABCD1", chromosome="X", position=153724635,
        ref="CAG", alt="C", name="Q472RfsX83", consequence="Frameshift deletion"
    ),

    # Galactosaemia (GALT gene, chr9)
    "GALT_Q188R": VariantDefinition(
        gene="GALT", chromosome="9", position=34648130,
        ref="A", alt="G", name="Q188R", consequence="Missense"
    ),

    # PKU - catalogue variant (PAH gene, chr12)
    "PKU_R408W_cat": VariantDefinition(
        gene="PAH", chromosome="12", position=102840507,
        ref="C", alt="T", name="R408W_cat", consequence="Missense"
    ),

    # MSUD (BCKDHA gene, chr19)
    "MSUD_Y438N": VariantDefinition(
        gene="BCKDHA", chromosome="19", position=41903438,
        ref="T", alt="A", name="Y438N", consequence="Missense"
    ),

    # MCADD (ACADM gene, chr1)
    "MCADD_K329E": VariantDefinition(
        gene="ACADM", chromosome="1", position=76190042,
        ref="A", alt="G", name="K329E", consequence="Missense"
    ),

    # Biotinidase Deficiency (BTD gene, chr3)
    "BTD_R538C": VariantDefinition(
        gene="BTD", chromosome="3", position=15686693,
        ref="C", alt="T", name="R538C", consequence="Missense"
    ),

    # Congenital Adrenal Hyperplasia (CYP21A2 gene, chr6)
    "CAH_Q319X": VariantDefinition(
        gene="CYP21A2", chromosome="6", position=32038265,
        ref="C", alt="T", name="Q319X", consequence="Nonsense"
    ),

    # Alagille Syndrome (JAG1 gene, chr20)
    "ALAGILLE_C1085Y": VariantDefinition(
        gene="JAG1", chromosome="20", position=10637684,
        ref="C", alt="T", name="C1085Y", consequence="Missense"
    ),

    # Cornelia de Lange R1777X (NIPBL gene, chr5)
    "CDL_R1777X": VariantDefinition(
        gene="NIPBL", chromosome="5", position=37020750,
        ref="G", alt="A", name="R1777X", consequence="Nonsense"
    ),

    # CHARGE splice variant (CHD7 gene, chr8)
    "CHARGE_splice": VariantDefinition(
        gene="CHD7", chromosome="8", position=60793012,
        ref="C", alt="T", name="splice_donor", consequence="Splice site"
    ),

    # --- Phase 4c: Oncology Hotspots ---

    # EGFR L858R (EGFR gene, chr7)
    "ONCO_EGFR_L858R": VariantDefinition(
        gene="EGFR", chromosome="7", position=55191822,
        ref="T", alt="G", name="L858R", consequence="Missense"
    ),

    # EGFR T790M (EGFR gene, chr7)
    "ONCO_EGFR_T790M": VariantDefinition(
        gene="EGFR", chromosome="7", position=55181378,
        ref="C", alt="T", name="T790M", consequence="Missense"
    ),

    # KRAS G12D (KRAS gene, chr12)
    "ONCO_KRAS_G12D": VariantDefinition(
        gene="KRAS", chromosome="12", position=25245349,
        ref="C", alt="T", name="G12D", consequence="Missense"
    ),

    # KRAS G12V (KRAS gene, chr12)
    "ONCO_KRAS_G12V": VariantDefinition(
        gene="KRAS", chromosome="12", position=25245349,
        ref="C", alt="A", name="G12V", consequence="Missense"
    ),

    # BRAF V600E (BRAF gene, chr7)
    "ONCO_BRAF_V600E": VariantDefinition(
        gene="BRAF", chromosome="7", position=140753336,
        ref="A", alt="T", name="V600E", consequence="Missense"
    ),

    # PIK3CA H1047R (PIK3CA gene, chr3)
    "ONCO_PIK3CA_H1047R": VariantDefinition(
        gene="PIK3CA", chromosome="3", position=179234297,
        ref="A", alt="G", name="H1047R", consequence="Missense"
    ),

    # PIK3CA E545K (PIK3CA gene, chr3)
    "ONCO_PIK3CA_E545K": VariantDefinition(
        gene="PIK3CA", chromosome="3", position=179218294,
        ref="G", alt="A", name="E545K", consequence="Missense"
    ),

    # TP53 R273C (TP53 gene, chr17)
    "ONCO_TP53_R273C": VariantDefinition(
        gene="TP53", chromosome="17", position=7673781,
        ref="G", alt="A", name="R273C", consequence="Missense"
    ),

    # TP53 R248W (TP53 gene, chr17)
    "ONCO_TP53_R248W": VariantDefinition(
        gene="TP53", chromosome="17", position=7673803,
        ref="G", alt="A", name="R248W", consequence="Missense"
    ),

    # NRAS Q61R (NRAS gene, chr1)
    "ONCO_NRAS_Q61R": VariantDefinition(
        gene="NRAS", chromosome="1", position=114713909,
        ref="T", alt="C", name="Q61R", consequence="Missense"
    ),
}


class MonogenicVariantInjector:
    """
    Inject variants into positioned fragments for monogenic conditions.

    For fetal fragments overlapping variant positions:
    - Heterozygous: 50% of fetal fragments carry the variant
    - Homozygous: 100% of fetal fragments carry the variant
    - Hemizygous (X-linked in males): 100% of fetal fragments carry the variant

    Expected VAF in mixed sample:
    - Heterozygous: FF * 0.5
    - Homozygous: FF * 1.0
    """

    def __init__(
        self,
        variant_db: Optional[Dict[str, VariantDefinition]] = None,
        seed: Optional[int] = None,
    ):
        """
        Initialize variant injector.

        Args:
            variant_db: Optional custom variant database
            seed: Random seed
        """
        self.rng = np.random.RandomState(seed)

        if variant_db is None:
            self.variant_db = COMMON_VARIANTS.copy()
        else:
            self.variant_db = variant_db

        logger.info(f"VariantInjector initialized with {len(self.variant_db)} variants")

    def get_variants_for_condition(
        self,
        condition: str,
    ) -> List[VariantDefinition]:
        """
        Get relevant variants for a condition.

        Args:
            condition: Condition name (e.g., "Cystic Fibrosis")

        Returns:
            List of VariantDefinitions
        """
        condition_lower = condition.lower().replace(" ", "").replace("-", "")

        # Map condition names to variant prefixes
        condition_map = {
            "cysticfibrosis": ["CF_"],
            "cf": ["CF_"],
            "sicklecell": ["SCD_"],
            "sicklecelldisease": ["SCD_"],
            "betathalassemia": ["BThal_"],
            "alphathalassemia": ["AThal_"],
            "taysachs": ["TSD_"],
            "spinalmuscularatrophy": ["SMA_"],
            "sma": ["SMA_"],
            "duchenne": ["DMD_"],
            "dmd": ["DMD_"],
            "pku": ["PKU_"],
            "phenylketonuria": ["PKU_"],
            "hemophilia": ["HemA_"],
            "hemophiliaa": ["HemA_"],
            "fragilex": ["FXS_"],
            "huntington": ["HD_"],
            "myotonicdystrophy": ["DM1_"],
            "dm1": ["DM1_"],
            "dmpk": ["DM1_"],
            "spinocerebellarataxia": ["SCA1_"],
            "sca1": ["SCA1_"],
            "atxn1": ["SCA1_"],
            "achondroplasia": ["ACHON_"],
            "neurofibromatosis": ["NF1_"],
            "nf1": ["NF1_"],
            "noonan": ["NOONAN_"],
            "marfan": ["MARFAN_"],
            "rett": ["RETT_"],
            "charge": ["CHARGE_"],
            "gaucher": ["GAUCHER_"],
            "canavan": ["CANAVAN_"],
            "tuberoussclerosis": ["TSC_"],
            "tsc": ["TSC_"],
            "smithlemliopitz": ["SLO_"],
            "corneliadelange": ["CDL_"],
            "treachercollins": ["TC_"],
            "bloom": ["BLOOM_"],
            "niemannpick": ["NPC_"],
            "fanconianemia": ["FA_"],
            "fanconi": ["FA_"],
            "mucopolysaccharidosis": ["MPS1_"],
            "mpsi": ["MPS1_"],
            "alport": ["ALPORT_"],
            "polycystickidney": ["ARPKD_"],
            "arpkd": ["ARPKD_"],
            # Phase 4a: Skeletal/RAS/Connective/Neuro
            "pfeiffer": ["PFEIFFER_"],
            "thanatophoric": ["THANA_"],
            "hypochondroplasia": ["HYPOCHON_"],
            "osteogenesisimperfecta": ["OI1_", "OI2_"],
            "costello": ["COSTELLO_"],
            "cfc": ["CFC_"],
            "cardiofaciocutaneous": ["CFC_"],
            "stickler": ["STICKLER_"],
            "dyrk1a": ["DYRK1A_"],
            "coffinsiris": ["ARID1B_"],
            "arid1b": ["ARID1B_"],
            "kat6a": ["KAT6A_"],
            "dravet": ["DRAVET_"],
            "scn1a": ["DRAVET_"],
            # Phase 4b: Treatable Conditions
            "pompe": ["POMPE_"],
            "adrenoleukodystrophy": ["ALD_"],
            "ald": ["ALD_"],
            "galactosaemia": ["GALT_"],
            "galactosemia": ["GALT_"],
            "msud": ["MSUD_"],
            "maplesyrup": ["MSUD_"],
            "mcadd": ["MCADD_"],
            "biotinidase": ["BTD_"],
            "congenitaladrenalhyperplasia": ["CAH_"],
            "cah": ["CAH_"],
            "alagille": ["ALAGILLE_"],
            # Phase 4c: Oncology Hotspots
            "egfr": ["ONCO_EGFR_"],
            "kras": ["ONCO_KRAS_", "NOONAN_KRAS_"],
            "braf": ["ONCO_BRAF_", "CFC_"],
            "pik3ca": ["ONCO_PIK3CA_"],
            "tp53": ["ONCO_TP53_"],
            "nras": ["ONCO_NRAS_"],
        }

        prefixes = []
        for key, vals in condition_map.items():
            if key in condition_lower:
                prefixes.extend(vals)
                break

        if not prefixes:
            logger.warning(f"No variants found for condition: {condition}")
            return []

        variants = []
        for name, variant in self.variant_db.items():
            for prefix in prefixes:
                if name.startswith(prefix):
                    variants.append(variant)
                    break

        return variants

    def inject_variants(
        self,
        fragments: List[PositionedFragment],
        condition: str,
        fetal_fraction: float,
        zygosity: str = "heterozygous",
    ) -> Tuple[List[PositionedFragment], Dict[str, Any]]:
        """
        Inject variants into fragments for a monogenic condition.

        Args:
            fragments: List of PositionedFragment objects
            condition: Condition name
            fetal_fraction: Fetal fraction
            zygosity: "heterozygous", "homozygous", or "hemizygous"

        Returns:
            Tuple of:
              - Modified fragments list
              - Injection statistics dict
        """
        variants = self.get_variants_for_condition(condition)
        if not variants:
            return fragments, {"condition": condition, "variants_applied": 0}

        # Use first variant for simplicity (can extend to compound het)
        variant = variants[0]

        # Calculate expected VAF
        if zygosity == "homozygous":
            carrier_prob = 1.0
        elif zygosity == "hemizygous":
            carrier_prob = 1.0
        else:  # heterozygous
            carrier_prob = 0.5

        expected_vaf = fetal_fraction * carrier_prob

        # Find fetal fragments overlapping variant position
        modified_fragments = []
        variants_introduced = 0
        eligible_count = 0

        for frag in fragments:
            # Check if fragment overlaps variant position
            if self._fragment_overlaps_variant(frag, variant):
                if frag.is_fetal:
                    eligible_count += 1
                    # Randomly apply variant based on carrier probability
                    if self.rng.random() < carrier_prob:
                        modified_frag = self._apply_variant_to_fragment(frag, variant)
                        modified_fragments.append(modified_frag)
                        variants_introduced += 1
                    else:
                        modified_fragments.append(frag)
                else:
                    # Maternal fragments don't carry fetal variants
                    modified_fragments.append(frag)
            else:
                modified_fragments.append(frag)

        observed_vaf = variants_introduced / eligible_count if eligible_count > 0 else 0

        stats = {
            "condition": condition,
            "variant": variant.name,
            "gene": variant.gene,
            "zygosity": zygosity,
            "fetal_fraction": fetal_fraction,
            "expected_vaf": expected_vaf,
            "observed_vaf": observed_vaf,
            "eligible_fragments": eligible_count,
            "variants_introduced": variants_introduced,
        }

        logger.info(
            f"Injected {variant.name} ({variant.gene}) into {variants_introduced}/{eligible_count} "
            f"eligible fragments, VAF={observed_vaf:.3f} (expected {expected_vaf:.3f})"
        )

        return modified_fragments, stats

    def _fragment_overlaps_variant(
        self,
        fragment: PositionedFragment,
        variant: VariantDefinition,
    ) -> bool:
        """Check if fragment overlaps variant position."""
        if fragment.chromosome != variant.chromosome:
            return False

        frag_start = fragment.position
        frag_end = fragment.position + fragment.length
        var_start = variant.position
        var_end = variant.position + max(len(variant.ref), 1)

        return frag_start <= var_end and frag_end >= var_start

    def _apply_variant_to_fragment(
        self,
        fragment: PositionedFragment,
        variant: VariantDefinition,
    ) -> PositionedFragment:
        """Apply variant to fragment sequence."""
        # Calculate offset within fragment
        offset = variant.position - fragment.position

        if offset < 0 or offset >= len(fragment.sequence):
            # Variant not within sequence bounds
            return fragment

        seq = fragment.sequence

        if variant.is_snv:
            # Simple SNV
            new_seq = seq[:offset] + variant.alt + seq[offset + 1:]
        elif variant.is_deletion:
            # Deletion
            del_len = len(variant.ref)
            new_seq = seq[:offset] + seq[offset + del_len:]
        elif variant.is_insertion:
            # Insertion
            new_seq = seq[:offset] + variant.alt + seq[offset:]
        else:
            # Complex variant - just mark it
            new_seq = seq

        # Recalculate GC content
        gc_count = new_seq.count('G') + new_seq.count('C')
        new_gc = gc_count / len(new_seq) if new_seq else fragment.gc_content

        # Create new fragment with variant info
        return PositionedFragment(
            sequence=new_seq,
            chromosome=fragment.chromosome,
            position=fragment.position,
            strand=fragment.strand,
            length=len(new_seq),
            gc_content=new_gc,
            is_fetal=fragment.is_fetal,
            bin_idx=fragment.bin_idx,
            variant_info={
                "gene": variant.gene,
                "variant": variant.name,
                "ref": variant.ref,
                "alt": variant.alt,
                "position": variant.position,
            },
        )

    def inject_multiple_conditions(
        self,
        fragments: List[PositionedFragment],
        conditions: List[str],
        fetal_fraction: float,
        zygosities: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[PositionedFragment], List[Dict[str, Any]]]:
        """
        Inject variants for multiple monogenic conditions.

        Args:
            fragments: List of fragments
            conditions: List of condition names
            fetal_fraction: Fetal fraction
            zygosities: Optional dict mapping condition to zygosity

        Returns:
            Tuple of modified fragments and list of stats dicts
        """
        all_stats = []
        current_fragments = fragments

        for condition in conditions:
            # Skip non-monogenic conditions
            if self._is_monogenic(condition):
                zygosity = "heterozygous"
                if zygosities and condition in zygosities:
                    zygosity = zygosities[condition]

                current_fragments, stats = self.inject_variants(
                    current_fragments,
                    condition,
                    fetal_fraction,
                    zygosity,
                )
                all_stats.append(stats)

        return current_fragments, all_stats

    def _is_monogenic(self, condition: str) -> bool:
        """Check if condition is monogenic (has variants to inject)."""
        variants = self.get_variants_for_condition(condition)
        return len(variants) > 0


def get_gene_region(gene: str) -> Tuple[str, int, int]:
    """
    Get genomic region for a gene (GRCh38).

    Returns:
        (chromosome, start, end) tuple
    """
    # Complete GRCh38 gene coordinates across all 59 monogenic + 4 repeat-expansion conditions
    gene_regions = {
        "CFTR": ("7", 117480025, 117668665),
        "HBB": ("11", 5225464, 5229395),
        "HBA1": ("16", 176680, 177522),
        "HBA2": ("16", 172847, 173710),
        "HEXA": ("15", 72335193, 72365089),
        "SMN1": ("5", 70924940, 70953015),
        "DMD": ("X", 31097677, 33339609),
        "PAH": ("12", 102755756, 102847709),
        "F8": ("X", 154835788, 155026531),
        "FMR1": ("X", 147911919, 147951127),
        "HTT": ("4", 3074680, 3243960),
        "FGFR3": ("4", 1793298, 1808872),
        "DMPK": ("19", 45769717, 45782572),
        "ATXN1": ("6", 16299122, 16761561),
        # Extended full GRCh38 coverage for all remaining catalogue genes (fixes TSC2 chr16, BRAF, EGFR, PIK3CA, etc.)
        "TSC2": ("16", 2047804, 2106000),
        "TSC1": ("9", 132891348, 132945269),
        "ABCD1": ("X", 153720000, 153750000),
        "ACADM": ("1", 75724347, 76200000),
        "ARID1B": ("6", 156776025, 157210779),
        "ASPA": ("17", 3472374, 3503405),
        "BCKDHA": ("19", 41397782, 41910000),
        "BLM": ("15", 90717347, 90816166),
        "BRAF": ("7", 140719327, 140924929),
        "BTD": ("3", 15601330, 15690000),
        "CHD7": ("8", 60678715, 61760000),
        "COL1A1": ("17", 50184096, 50201632),
        "COL1A2": ("7", 94394561, 94431227),
        "COL2A1": ("12", 47972965, 48004481),
        "COL4A5": ("X", 108439826, 108697545),
        "CYP21A2": ("6", 32038260, 32041670),
        "DHCR7": ("11", 71434409, 71448427),
        "DYRK1A": ("21", 37365573, 37775000),
        "EGFR": ("7", 55019017, 55211628),
        "FANCA": ("16", 89737549, 89860000),
        "FBN1": ("15", 48408016, 48750000),
        "FGFR1": ("8", 38400215, 38468834),
        "GAA": ("17", 80101530, 80119881),
        "GALT": ("9", 34646586, 34650595),
        "GBA": ("1", 155234452, 155244699),
        "HRAS": ("11", 532242, 537287),
        "IDUA": ("4", 986997, 1004562),
        "JAG1": ("20", 10637680, 10674046),
        "KAT6A": ("8", 41786997, 41932155),
        "KRAS": ("12", 25205246, 25250936),
        "MECP2": ("X", 154021573, 154097731),
        "NF1": ("17", 29650000, 31382116),
        "NIPBL": ("5", 36876769, 37066413),
        "NPC1": ("18", 23506184, 23586506),
        "NRAS": ("1", 114704469, 114716771),
        "PIK3CA": ("3", 179148114, 179240093),
        "PKHD1": ("6", 50870000, 52087064),
        "PTPN11": ("12", 112418351, 112509918),
        "RAF1": ("3", 12583601, 12664226),
        "SCN1A": ("2", 165984641, 166149161),
        "TCOF1": ("5", 150357547, 150400221),
        "TP53": ("17", 7661779, 7687550),
    }

    if gene in gene_regions:
        return gene_regions[gene]
    for variant in COMMON_VARIANTS.values():
        genes = [part.strip() for part in variant.gene.split("/")]
        if gene in genes and variant.chromosome:
            pad = 10_000
            return (
                variant.chromosome,
                max(0, variant.position - pad),
                variant.position + pad,
            )
    raise ValueError(f"Unknown gene: {gene}")
