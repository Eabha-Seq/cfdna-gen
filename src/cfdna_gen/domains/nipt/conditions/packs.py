"""Clinical condition pack groupings for NIPT validation panels."""

from __future__ import annotations

from typing import Optional

from loguru import logger

from .registry import ConditionRegistry, load_condition_registry

PACK_DEFINITIONS: dict[str, list[str]] = {
    "standard-nipt": [
        "Trisomy 21",
        "Trisomy 18",
        "Trisomy 13",
        "45,X (Turner syndrome)",
        "47,XXY (Klinefelter syndrome)",
        "47,XYY",
        "47,XXX (Triple X syndrome)",
    ],
    "extended-nipt": [
        "Trisomy 21",
        "Trisomy 18",
        "Trisomy 13",
        "45,X (Turner syndrome)",
        "47,XXY (Klinefelter syndrome)",
        "47,XYY",
        "47,XXX (Triple X syndrome)",
        "Deletion 22q11.2 (DiGeorge syndrome)",
        "Deletion 5p (Cri du chat)",
        "1p36 deletion syndrome",
        "Prader-Willi syndrome",
        "Angelman syndrome",
        "Spinal Muscular Atrophy",
        "Cystic Fibrosis",
    ],
    "treatable-prenatal": [
        "Pompe Disease",
        "Adrenoleukodystrophy",
        "Galactosaemia",
        "Phenylketonuria",
        "Maple Syrup Urine Disease",
        "Medium-Chain Acyl-CoA Dehydrogenase Deficiency",
        "Biotinidase Deficiency",
        "Congenital Adrenal Hyperplasia",
        "Spinal Muscular Atrophy",
        "Cystic Fibrosis",
        "Alagille Syndrome",
    ],
    "skeletal-dysplasia": [
        "Achondroplasia",
        "Pfeiffer syndrome",
        "Thanatophoric dysplasia type I",
        "Hypochondroplasia",
        "Osteogenesis imperfecta (COL1A1)",
        "Osteogenesis imperfecta (COL1A2)",
        "Stickler syndrome",
    ],
    "rasopathy": [
        "Noonan syndrome",
        "Noonan syndrome (RAF1)",
        "Noonan syndrome (KRAS)",
        "Costello syndrome",
        "Cardiofaciocutaneous syndrome",
    ],
    "oncology-hotspot": [
        "EGFR L858R",
        "EGFR T790M",
        "KRAS G12D",
        "KRAS G12V",
        "BRAF V600E",
        "PIK3CA H1047R",
        "PIK3CA E545K",
        "TP53 R273C",
        "TP53 R248W",
        "NRAS Q61R",
    ],
}


class PackRegistry:
    """Registry for named clinical condition packs."""

    def __init__(self, condition_registry: Optional[ConditionRegistry] = None):
        self._packs = dict(PACK_DEFINITIONS)
        self._condition_registry = condition_registry

    def get_pack(self, pack_name: str) -> list[str]:
        if pack_name == "comprehensive-prenatal":
            registry = self._condition_registry or load_condition_registry()
            return [c.name for c in registry.get_all()]
        if pack_name not in self._packs:
            raise KeyError(
                f"Unknown pack: {pack_name}. Available: {', '.join(self.list_packs())}"
            )
        return list(self._packs[pack_name])

    def list_packs(self) -> list[str]:
        return sorted(list(self._packs.keys()) + ["comprehensive-prenatal"])

    def validate_pack(
        self, pack_name: str, registry: Optional[ConditionRegistry] = None
    ) -> dict[str, list[str]]:
        reg = registry or self._condition_registry or load_condition_registry()
        conditions = self.get_pack(pack_name)
        found = [c for c in conditions if c in reg]
        missing = [c for c in conditions if c not in reg]
        if missing:
            logger.warning(f"Pack '{pack_name}' has {len(missing)} missing conditions: {missing}")
        return {"found": found, "missing": missing}
