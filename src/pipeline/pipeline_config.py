"""
Shared constants for the embedding/labeling/classification pipeline.
"""

import re
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------
DATA_DIR = Path("data/processed")

SENTENCES_PATH = DATA_DIR / "sentences.parquet"
EMBEDDINGS_PATH = DATA_DIR / "embeddings" / "qwen3-embedding-4b" / "embeddings.npy"
LABELS_PATH = DATA_DIR / "llm_labels.parquet"
CLASSIFIER_PATH = DATA_DIR / "classifier.pkl"
CLASSIFIED_PATH = DATA_DIR / "classified_sentences.parquet"

# ---------------------------------------------------------------------------
# Model / classification settings
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-4B"
EMBEDDING_DIMS = 2560
LABELING_MODEL = "gpt-4.1-mini"
CLASSIFICATION_THRESHOLD = 0.75
MIN_SENTENCES_PER_REPORT = 5

# ---------------------------------------------------------------------------
# Pipeline variants
# ---------------------------------------------------------------------------
# A variant re-runs the classification step on a different labeling/embedding
# model pair (used for the API-vs-local robustness replication).  The default
# (no variant) is the mainline GPT-4.1-mini labels + Qwen3-Embedding-4B paths
# declared above.  Each variant name maps to its embedding directory under
# data/processed/embeddings/; label, classifier and output paths are derived by
# suffixing the variant name, which is what src/analysis/pipeline_comparison.py
# expects (llm_labels_qwen35.parquet, classified_sentences_qwen35.parquet).
VARIANT_EMBEDDING_DIRS = {
    "qwen35": "qwen3-embedding-8b",  # Qwen3.5-27B labels + Qwen3-Embedding-8B
}


def variant_paths(variant: str) -> dict:
    """Return the embeddings/labels/classifier/classified paths for a variant."""
    if variant not in VARIANT_EMBEDDING_DIRS:
        known = ", ".join(sorted(VARIANT_EMBEDDING_DIRS)) or "(none)"
        raise KeyError(f"Unknown pipeline variant {variant!r}. Known variants: {known}")

    emb_dir = VARIANT_EMBEDDING_DIRS[variant]
    return {
        "embeddings": DATA_DIR / "embeddings" / emb_dir / "embeddings.npy",
        "labels": DATA_DIR / f"llm_labels_{variant}.parquet",
        "classifier": DATA_DIR / f"classifier_{variant}.pkl",
        "classified": DATA_DIR / f"classified_sentences_{variant}.parquet",
    }


# ---------------------------------------------------------------------------
# Non-drug drug_key values  (reports to flag, not remove)
# ---------------------------------------------------------------------------
NONDRUG_KEYS = {
    "dreams",
    "meditation",
    "yoga",
    "breathwork_pranayama",
    "breathing",
    "sleep_deprivation",
    "fever",
    "endogenous",
    "humor",
    "fasting",
    "floatation_tank",
    "obe",
    "devices",
    "animals",
    "guiding",
    "drug_testing",
}

# ---------------------------------------------------------------------------
# Drug-class mapping  --  THIS IS THE CANONICAL SOURCE.
#
# Drug class is a property of a REPORT, not of a drug_key.
# Three layers, all defined in this file:
#   1. DRUG_CLASS_MAP: drug_key -> class.  Keys absent from it fall to "Other",
#      which is why "Other" never appears as a value.
#   2. Report-level rules applied on top of the map by classify_reports():
#      EXCLUDED_KEYS (generic vaults dropped from every class analysis), the
#      harmala co-substance rule (HARMALA_KEYS, HARMALA_DOSE_QUALIFIERS,
#      HARMALA_TITLE_PATTERN) and MANUAL_EXCLUDED_EXP_IDS.  Excluded reports
#      get the sentinel class EXCLUDED_CLASS ("Excluded"), which is NOT "Other".
#   3. The materialised table data/processed/report_classes.parquet
#      (exp_id, drug_key, drug_class, class_rule), written by
#      src/pipeline/build_report_classes.py.
#
# Every analysis gets its classes from the table, joined on exp_id:
#   from src.pipeline.pipeline_config import apply_report_classes
#   df = apply_report_classes(df)        # sets drug_class, drops "Excluded"
# Do not map drug_key to a class anywhere else: a key-level lookup silently
# misses the harmala rule and the exclusions.
#
# Keys are the *Erowid drug_key vocabulary*, lowercased and underscored
# (e.g. "salvia_divinorum", "2cb", "pharms_zolpidem").  The drug_key column
# in reports.parquet / sentences.parquet uses mixed case ("Mushrooms"), so
# always look up via .str.lower().
#
# Companion source of truth for figure colours/labels: src/core/style.py
# (DRUG_CLASS_ORDER, DRUG_CLASS_COLORS, DOMAIN_* constants).
# ---------------------------------------------------------------------------
DRUG_CLASS_MAP = {
    # --- Psychedelics ---------------------------------------------------------
    # Classic
    "lsd": "Psychedelic",
    "mushrooms": "Psychedelic",
    "dmt": "Psychedelic",
    "5meodmt": "Psychedelic",
    "morning_glory": "Psychedelic",
    "hb_woodrose": "Psychedelic",
    "cacti_mescalinecontaining": "Psychedelic",
    "mescaline": "Psychedelic",
    "ayahuasca": "Psychedelic",
    # Phenethylamines (2C-x, DOx, NBOMe)
    "2cb": "Psychedelic",
    "2ci": "Psychedelic",
    "2ce": "Psychedelic",
    "2cc": "Psychedelic",
    "2cd": "Psychedelic",
    "2cp": "Psychedelic",
    "2ct7": "Psychedelic",
    "2ct2": "Psychedelic",
    "2ct4": "Psychedelic",
    "2ct21": "Psychedelic",
    "2cbfly": "Psychedelic",
    "bk2cb": "Psychedelic",
    "doc": "Psychedelic",
    "dob": "Psychedelic",
    "dom": "Psychedelic",
    "doi": "Psychedelic",
    "dopr": "Psychedelic",
    "tma2": "Psychedelic",
    "allylescaline": "Psychedelic",
    "methallylescaline": "Psychedelic",
    "25inbome": "Psychedelic",
    "25cnbome": "Psychedelic",
    "25bnbome": "Psychedelic",
    "nbome_series": "Psychedelic",
    "bromodragonfly": "Psychedelic",
    # Tryptamines
    "4acodmt": "Psychedelic",
    "4homet": "Psychedelic",
    "4homipt": "Psychedelic",
    "4hodipt": "Psychedelic",
    "4hodet": "Psychedelic",
    "4acodet": "Psychedelic",
    "4acomipt": "Psychedelic",
    "4acodipt": "Psychedelic",
    "4acomet": "Psychedelic",
    "amt": "Psychedelic",
    "5meoamt": "Psychedelic",
    "5meodipt": "Psychedelic",
    "5meomipt": "Psychedelic",
    "5meodalt": "Psychedelic",
    "dpt": "Psychedelic",
    "dipt": "Psychedelic",
    "changa": "Psychedelic",
    # Lysergamides
    "1plsd": "Psychedelic",
    "allad": "Psychedelic",
    "ald52": "Psychedelic",
    "ethlad": "Psychedelic",
    "lsz": "Psychedelic",
    # Plant sources (tryptamine / harmala)
    "anadenanthera_colubrina": "Psychedelic",
    "anadenanthera_peregrina": "Psychedelic",
    "acacia": "Psychedelic",
    # Harmala sources are Psychedelic in the map, but the report-level rule
    # (classify_reports, HARMALA_KEYS) excludes reports without a qualifying
    # psychedelic co-substance.
    "banisteriopsis_caapi": "Psychedelic",
    "harmala_alkaloids": "Psychedelic",
    "iboga_alkaloid_group": "Psychedelic",
    # Voacanga africana follows the iboga alkaloids.
    "voacanga_africana": "Psychedelic",
    # --- Dissociatives --------------------------------------------------------
    "dxm": "Dissociative",
    "ketamine": "Dissociative",
    "pcp": "Dissociative",
    "arylcyclohexylamines": "Dissociative",
    "nitrous_oxide": "Dissociative",
    "3meopcp": "Dissociative",
    "3hopcp": "Dissociative",
    "3meopce": "Dissociative",
    "2oxopce": "Dissociative",
    "2fluorodeschloroketamine": "Dissociative",
    "deschloroketamine": "Dissociative",
    # Salvinorin A is a kappa-opioid agonist, not a serotonergic psychedelic.
    "salvia_divinorum": "Dissociative",
    # --- Empathogens ----------------------------------------------------------
    "mdma": "Empathogen",
    "mda": "Empathogen",
    "6apb": "Empathogen",
    "5mapb": "Empathogen",
    "mdai": "Empathogen",
    # --- Stimulants -----------------------------------------------------------
    "cocaine": "Stimulant",
    "amphetamines": "Stimulant",
    "methamphetamine": "Stimulant",
    "coca": "Stimulant",
    "pharms_methylphenidate": "Stimulant",
    "ethylphenidate": "Stimulant",
    "lisdexamfetamine": "Stimulant",
    "modafinil": "Stimulant",
    "adrafinil": "Stimulant",
    "ephedrine": "Stimulant",
    "pharms_propylhexedrine": "Stimulant",
    "4fluoroamphetamine": "Stimulant",
    "2fluoromethamphetamine": "Stimulant",
    "3fphenmetrazine": "Stimulant",
    "bzp": "Stimulant",
    "piperazines": "Stimulant",
    "mdpv": "Stimulant",
    # Cathinones, khat and methiopropamine are stimulants; caffeine and
    # tobacco are not mapped (fall to Other).
    "2_3_or_4methylmethcathinone": "Stimulant",
    "methylone": "Stimulant",
    "bkmbdb": "Stimulant",
    "catha_edulis": "Stimulant",
    "methiopropamine": "Stimulant",
    # --- Depressants ----------------------------------------------------------
    "alcohol": "Depressant",
    "benzodiazepines": "Depressant",
    "ghb": "Depressant",
    "gbl": "Depressant",
    "14butanediol": "Depressant",
    "barbiturates": "Depressant",
    "kava": "Depressant",
    "smarts_phenibut": "Depressant",
    "pharms_gabapentin": "Depressant",
    "pharms_pregabalin": "Depressant",
    "pharms_zolpidem": "Depressant",
    "butalbital": "Depressant",
    "absinthe": "Depressant",
    "pharms_carisoprodol": "Depressant",
    "pharms_zopiclone": "Depressant",
    # --- Cannabinoids ---------------------------------------------------------
    "cannabis": "Cannabinoid",
    "cannabinoid_receptor_agonists": "Cannabinoid",
    "am2201": "Cannabinoid",
    # --- Opioids --------------------------------------------------------------
    "opioids": "Opioid",
    "opiates": "Opioid",
    "heroin": "Opioid",
    "kratom": "Opioid",
    "hydrocodone": "Opioid",
    "codeine": "Opioid",
    "morphine": "Opioid",
    "methadone": "Opioid",
    "hydromorphone": "Opioid",
    "pharms_buprenorphine": "Opioid",
    "tapentadol": "Opioid",
    # --- Deliriants -----------------------------------------------------------
    "datura": "Deliriant",
    "diphenhydramine": "Deliriant",
    "nutmeg": "Deliriant",
    "dimenhydrinate": "Deliriant",
    "brugmansia": "Deliriant",
    "belladonna": "Deliriant",
    "chlorpheniramine_maleate": "Deliriant",
    "benzydamine": "Deliriant",
    # Amanita muscaria: muscimol is a GABA-A agonist, not a serotonergic
    # psychedelic.
    "amanitas": "Deliriant",
}


# ---------------------------------------------------------------------------
# Report-level class rules
# ---------------------------------------------------------------------------
#: Sentinel class for reports removed from every analysis that uses drug class
#: (including the pooled references computed inside those analyses).  It is
#: not "Other": Other is the analysed residual, Excluded is dropped.
EXCLUDED_CLASS = "Excluded"

#: Generic Erowid vaults that are usages, not drug classes.
EXCLUDED_KEYS = {"pharmaceuticals", "inhalants"}

#: Keys classed by co-substance rather than by drug_key alone.
#: A report under one of these keys stays Psychedelic only if its dose chart
#: (dose_substances_unique) names a qualifying psychedelic co-substance or its
#: Erowid substance title (the `substance` column) matches
#: HARMALA_TITLE_PATTERN; every other report under these keys is Excluded.
HARMALA_KEYS = {"harmala_alkaloids", "banisteriopsis_caapi"}

#: Qualifying co-substances, as the exact lowercased dose-chart names found in
#: data/reports.parquet: DMT and DMT sources (M. tenuiflora, Mimosa spp.,
#: P. viridis, D. cabrerana, Phalaris, Virola, Acacia confusa, ayahuasca /
#: huasca brew, changa), MET, AMT, psilocybin mushrooms (bare "Mushrooms" and
#: named Psilocybe / Panaeolus species), LSD, LSA, morning glory, H.B.
#: woodrose, Turbina corymbosa, mescaline and mescaline cacti, and
#: Tabernanthe iboga.  NOT qualifying: other harmala sources
#: (Syrian rue, B. caapi, passion flower, harmine, harmaline, THH, MAOIs),
#: G. spectabilis, Datura, Salvia divinorum and all non-psychedelics.
#: Salvia is not on the list (it is Dissociative), so the 4 harmala +
#: salvia-only reports (35731, 53881, 62109, 75174) are Excluded.
HARMALA_DOSE_QUALIFIERS = frozenset({
    # DMT and DMT sources
    "dmt", "mimosa tenuiflora", "mimosa spp", "psychotria viridis",
    "diplopterys cabrerana", "phalaris grass", "virola spp", "acacia confusa",
    "ayahuasca", "huasca brew", "changa",
    # other tryptamines
    "met", "amt",
    # psilocybin mushrooms
    "mushrooms", "p cubensis", "p cyanescens", "p mexicana", "p semilanceata",
    "p tampanensis", "p atlantis", "panaeolus cyanescens",
    # lysergamides and their plant sources
    "lsd", "lsa", "morning glory", "h b woodrose", "turbina corymbosa",
    # mescaline and mescaline cacti
    "mescaline", "t pachanoi", "t terscheckii",
    # iboga
    "tabernanthe iboga",
})

#: The same qualifying list as case-insensitive patterns on the Erowid
#: substance title.  The bare word "huasca" is deliberately NOT a pattern: a
#: brew qualifies through its named DMT source ("Huasca Brew (B. caapi,
#: Syrian Rue, & Datura)" does not qualify).  G. spectabilis titles do not
#: contain "mushroom" and so do not match.
HARMALA_TITLE_PATTERN = (
    r"\bdmt\b|tenuiflor|mimosa|hostilis|p\. ?viridis|psychotria|cabrerana|"
    r"diplopterys|phalaris|virola|v\. elongata|acacia|ayahuasca|changa|"
    r"\bmet\b|\bamt\b|mushroom|psilocyb|cubensis|panaeolus|\blsd\b|\blsa\b|"
    r"morning glory|woodrose|a\. nervosa|turbina|mescaline|cacti|pachanoi|"
    r"terscheckii|peyote|san pedro|iboga"
)

#: Reports removed by hand: exp_id (string) -> reason, each with its
#: documented reason.  Manual exclusion takes precedence over every other
#: rule (class_rule "manual_excluded").  To add or remove one, edit this dict,
#: then rerun build_report_classes.py, refresh_drug_class.py and the
#: class-dependent regeneration.
MANUAL_EXCLUDED_EXP_IDS: dict = {
    # "Customs Seizure (B. caapi & P. viridis)", empty dose chart: the title
    # rule would keep it as Psychedelic, but it does not describe ingestion.
    "67347": "customs seizure, no ingestion",
}

#: class_rule values written to report_classes.parquet.
CLASS_RULES = (
    "map",                       # class from DRUG_CLASS_MAP (absent key -> Other)
    "nondrug",                   # NONDRUG_KEYS: class Other; dropped downstream by exclude_nondrug
    "excluded_key",              # EXCLUDED_KEYS -> Excluded
    "harmala_cosubstance_kept",  # HARMALA_KEYS with a qualifying co-substance -> Psychedelic
    "harmala_excluded",          # HARMALA_KEYS without one -> Excluded
    "manual_excluded",           # MANUAL_EXCLUDED_EXP_IDS -> Excluded
)

REPORTS_PATH = Path("data/reports.parquet")
REPORT_CLASSES_PATH = DATA_DIR / "report_classes.parquet"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _key_class(drug_key: "pd.Series") -> "pd.Series":
    """drug_key -> class from DRUG_CLASS_MAP alone (lowercased; absent -> Other).

    Private on purpose: this is only layer 1 of the rule.  Analyses must use
    apply_report_classes() / load_report_classes().
    """
    return drug_key.str.lower().map(DRUG_CLASS_MAP).fillna("Other")


def harmala_qualifies(dose_substances, title) -> bool:
    """True if a harmala/caapi report names a qualifying psychedelic co-substance."""
    names = {str(x).lower() for x in (dose_substances if dose_substances is not None else [])}
    if names & HARMALA_DOSE_QUALIFIERS:
        return True
    return bool(re.search(HARMALA_TITLE_PATTERN, title or "", flags=re.IGNORECASE))


def classify_reports(reports: "pd.DataFrame") -> "pd.DataFrame":
    """Apply the full report-level class rule to a reports frame.

    Needs columns exp_id, drug_key, substance (the Erowid substance title) and
    dose_substances_unique.  Returns exp_id, drug_key, drug_class, class_rule
    (text-free).  Precedence: manual exclusion > excluded key > harmala rule >
    non-drug key > map.
    """
    reports = reports.reset_index(drop=True)
    key = reports["drug_key"].str.lower()
    out = pd.DataFrame({
        "exp_id": reports["exp_id"].astype(str),
        "drug_key": reports["drug_key"],
        "drug_class": _key_class(reports["drug_key"]),
        "class_rule": "map",
    })

    out.loc[key.isin(NONDRUG_KEYS), "class_rule"] = "nondrug"

    harm = key.isin(HARMALA_KEYS)
    qual = pd.Series(False, index=out.index)
    qual[harm] = [harmala_qualifies(d, t) for d, t in
                  zip(reports.loc[harm, "dose_substances_unique"],
                      reports.loc[harm, "substance"])]
    out.loc[harm & qual, "drug_class"] = "Psychedelic"
    out.loc[harm & qual, "class_rule"] = "harmala_cosubstance_kept"
    out.loc[harm & ~qual, "drug_class"] = EXCLUDED_CLASS
    out.loc[harm & ~qual, "class_rule"] = "harmala_excluded"

    excl = key.isin(EXCLUDED_KEYS)
    out.loc[excl, "drug_class"] = EXCLUDED_CLASS
    out.loc[excl, "class_rule"] = "excluded_key"

    manual = out["exp_id"].isin(set(MANUAL_EXCLUDED_EXP_IDS))
    out.loc[manual, "drug_class"] = EXCLUDED_CLASS
    out.loc[manual, "class_rule"] = "manual_excluded"
    return out


def load_report_classes(path=None) -> "pd.DataFrame":
    """Read the materialised report-level class table (one row per exp_id)."""
    path = Path(path) if path is not None else _REPO_ROOT / REPORT_CLASSES_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run .venv/Scripts/python.exe "
            "src/pipeline/build_report_classes.py")
    rc = pd.read_parquet(path)
    if rc["exp_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate exp_id")
    return rc


_REPORT_CLASS_CACHE: dict = {}


def report_class_lookup() -> "pd.Series":
    """exp_id (str) -> drug_class from report_classes.parquet (cached per process)."""
    if "s" not in _REPORT_CLASS_CACHE:
        _REPORT_CLASS_CACHE["s"] = load_report_classes().set_index("exp_id")["drug_class"]
    return _REPORT_CLASS_CACHE["s"]


def apply_report_classes(df: "pd.DataFrame", drop_excluded: bool = True,
                         exp_col: str = "exp_id", verbose: bool = True) -> "pd.DataFrame":
    """Set df["drug_class"] from the report-level table, then drop Excluded rows.

    This is the one way an analysis gets a drug class.  Any stored drug_class
    column is overwritten, so a stale materialised column cannot leak in.
    Raises if an exp_id is missing from the table.  drop_excluded=False keeps
    the "Excluded" rows (for tables that report the exclusion itself).
    """
    cls = df[exp_col].astype(str).map(report_class_lookup())
    if cls.isna().any():
        missing = df.loc[cls.isna(), exp_col].astype(str).unique()
        raise KeyError(f"{len(missing)} exp_id not in report_classes.parquet, "
                       f"e.g. {list(missing[:5])}")
    out = df.copy()
    out["drug_class"] = cls.values
    if drop_excluded:
        mask = out["drug_class"] == EXCLUDED_CLASS
        if verbose:
            print(f"  [report classes] dropped {int(mask.sum()):,} rows of "
                  f"{out.loc[mask, exp_col].nunique():,} Excluded reports")
        out = out.loc[~mask]
    return out


def is_nondrug(series: "pd.Series") -> "pd.Series":
    """Return boolean mask for non-drug drug_key values."""
    return series.str.lower().isin(NONDRUG_KEYS)
