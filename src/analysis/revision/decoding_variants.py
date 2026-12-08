"""
Decoding variants (sensitivity analyses).

Answers two objections to the mainline fine-grained decoding (13 groups)
(src/analysis/intero_decoding.py):

1. Taxonomy. The fine-grained target mixes single drugs with classes.
   Variant ``eight_class`` decodes the canonical
   eight-class report-level ``drug_class`` (pipeline_config.apply_report_classes;
   Other and Excluded dropped), with the same features, estimators, CV folds,
   split and selection rule.

2. Substance names. Bodily sentences may still name the drug. Variant
   ``eight_class_masked`` removes, in memory, every interoceptive sentence
   whose text contains a substance name, rebuilds the domain and topic
   proportions and the score summaries from the remaining sentences, and
   reruns the eight-class decoding. A control variant
   ``eight_class_masked_set_unmasked`` uses the unmasked features on exactly
   the masked report set, so masking is compared on identical reports.

Selection rule: within each feature set the
estimator with the highest mean 5-fold training-CV macro-F1 is chosen; the
feature set is chosen by that same CV score. The held-out 20% test set
(stratified, seed 42) is touched once per variant, for the selected
feature set and estimator only.

No sentence text is written anywhere: name matching happens in memory and
only counts leave this script.

Usage (repo root):
    .venv/Scripts/python.exe src/analysis/revision/decoding_variants.py
"""

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import LabelEncoder

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.analysis import intero_decoding as idc  # noqa: E402
from src.core.style import DRUG_CLASS_DISPLAY_ORDER, INTERO_DOMAINS  # noqa: E402
from src.pipeline.pipeline_config import DRUG_CLASS_MAP, apply_report_classes  # noqa: E402

OUT_DIR = _root / "results" / "revision" / "decoding"
MAINLINE_DIR = _root / "results" / "decoding"

# ---------------------------------------------------------------------------
# Substance-name vocabulary
# ---------------------------------------------------------------------------

#: Common names and slang plus the class words
#: themselves (a sentence saying "the opiate warmth" names the class).
EXTRA_NAMES = [
    "mdma", "lsd", "acid", "shroom", "shrooms", "mushroom", "mushrooms",
    "weed", "cannabis", "marijuana", "ketamine", "dxm", "salvia", "cocaine",
    "coke", "crack", "meth", "methamphetamine", "amphetamine", "adderall",
    "alcohol", "booze", "beer", "wine", "vodka", "whiskey", "kratom", "benzo",
    "benzos", "xanax", "valium", "klonopin", "heroin", "opium", "ecstasy",
    "molly", "dmt", "ayahuasca", "psilocybin", "mescaline", "peyote", "datura",
    "nutmeg", "diphenhydramine", "benadryl", "ghb", "pcp", "nitrous",
    "psychedelic", "dissociative", "empathogen", "entactogen", "stimulant",
    "cannabinoid", "opioid", "opiate", "depressant", "deliriant",
    "benzodiazepine", "barbiturate", "tryptamine", "phenethylamine",
    "lysergamide",
]

#: Tokens that are not substance names: function words, forms, routes,
#: vehicles, body and experience words, places, colours, descriptors. A
#: candidate phrase containing any of these is dropped, so body words such as
#: "sweating" or "pulse" (which occur as Erowid substance labels for non-drug
#: reports) never mask an interoceptive sentence.
STOP_TOKENS = set("""
a an and or the of with w in on to for from as at by i my me it is be not no
after during then plus vs etc aka like likely possibly presumed suspected
suspect speculated speculative believed tentative unknown uknown unkown
unidentified unspecified various other others same mixed mix mixture combo
combos combination misc generic product products substance substances drug
drugs medication medications meds pill pills tablets tablet capsules caps
powder powdered liquid paste oil extract extracts extracted extraction extact
tincture tinctures tincure tinture resin crystal crystals seed seeds leaf
leaves root roots rootbark bark flower flowers stem berries berry beans plant
plants herb herbs herbal tea teabags water food milk juice honey drink drinks
fruit nut nuts gum cheese chocolate cookies brownie brownies edible edibles
gummies gummy syrup drops patch patches spray ointment gel fresh dried whole
raw pure oral smoked smoking snorted insufflated injected iv im sublingual
vaporized vape base salt salts hcl hci fumarate citrate sulfate sulphate
acetate group series alkaloid alkaloids receptor agonist agonists containing
mescalinecontaining morning glory glories red blue black white green brown
gold golden silver pink purple yellow big giant super ultra extreme high hard
cold hot heart hearts blood sweat sweating pulse fever breathing breathwork
hyperventilation hyperventilating breath pain headache headaches migraine
migraines nausea sleep dream dreams dreaming fasting exercise yoga bodywork
massage meditation mindfulness music sound audio light lights machine tank
tanks floatation sauna lodge chanting prayer ritual sex pregnancy hypothermia
narcosis oxygen police customs conferences bad good new old day night party
club rock stone mad kind type strain var spp sp inhalator inhaler withdrawal
dependence addiction therapy school hospital report reported repeated
separately sometimes occasional daily first second recent synthetic organic
natural homemade instant commercial common greater lesser wild lady ladys man
guy king queen angel demon dragon spirit shaman warrior teacher mountain sea
earth sky star moon sun space cloud haze fire ice diamond miracle magic
mystical sacred lily lotus lemon balm thistle slipper grass mate betel cohosh
wort johns st vitamin vitamins supplement supplements nitrogen carbon dioxide
nitric oxide maleate hydrate brew speed don met bod bz mal ape amma dip tar
loop mem quid posh sence mojo medusa wicked tribe bali basel czech thai
mexican african amazonian bolivian cambodian indonesian philippines
california ecuadorean ecuadorian oaxacan peruvians peruvian hawaiian filipino
indian dutch china london miami india uk finnish siberian nde obe hppd
hypnagogia cops explosion software recital sychronicity veganism urinalysis
electrolytes endogenous racemic substituted glass ground columnar cartridge
pods running ginger spearmint peppermint mint garlic cinnamon wasabi cayenne
habanero pepper oregano thyme marjoram tarragon dill chives grapefruit cloves
chamomile lavender malt bath plus energy drink diet intense double true
dream sauce paint thinner spray pepsi cola sweet press floating panic peace
trance zone smoke bliss hypnotic karma tranquility tranquilty scope drill spike
stinger galaxy genie apocalypse armageddon moonlight nightcap synergy boosters
blend blends husk analogue infusion bee mace rap dox naa cpm snowblind
trainwreck tnt stilton decaf lollipops marshmallow
""".split())

#: Words that precede or follow "acid" when it is not LSD.
ACID_NOT_LSD_BEFORE = {"stomach", "lactic", "amino", "folic", "uric", "citric",
                       "ascorbic", "hydrochloric", "gastric", "fatty",
                       "battery", "boric", "nucleic"}
ACID_NOT_LSD_AFTER = {"reflux", "indigestion"}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_BREAK_GAP_RE = re.compile(r"[,;:!?()\[\]\"]")


def _tokens(s: str) -> list:
    return _TOKEN_RE.findall(s.lower())


def _ok_tokens(toks) -> bool:
    if not toks:
        return False
    if any(t in STOP_TOKENS for t in toks):
        return False
    squashed = "".join(toks)
    return len(squashed) >= 3 and re.search(r"[a-z]", squashed) is not None


def build_name_vocabulary(meta: pd.DataFrame) -> pd.DataFrame:
    """Canonical substance names with their source.

    Sources: DRUG_CLASS_MAP keys and every drug_key in the parquet (whole key
    and its individual tokens), the report-level ``substance`` field and the
    ``dose_substances_unique`` lists (split into pieces, kept as phrases),
    and EXTRA_NAMES. Names are lowercased and split into alphanumeric tokens;
    a name is dropped if any token is a STOP_TOKEN or it is shorter than three
    characters.
    """
    rows = []

    def add(toks, source):
        if _ok_tokens(toks):
            rows.append((" ".join(toks), source))

    keys = set(DRUG_CLASS_MAP) | set(meta["drug_key"].dropna().str.lower())
    for k in keys:
        k2 = re.sub(r"^(pharms|smarts|products)_", "", k)
        toks = [t for t in k2.split("_") if t]
        add(_tokens(" ".join(toks)), "drug_key")
        for t in toks:
            add(_tokens(t), "drug_key_token")

    split_re = r"\s*(?:&|\(|\)|,|;|\[|\]|/|\+|\s-\s)\s*"
    for s in meta["substance"].dropna().unique():
        for piece in re.split(split_re, s.lower()):
            add(_tokens(piece), "substance")
    seen = set()
    for lst in meta["dose_substances_unique"]:
        if lst is None:
            continue
        for s in lst:
            if s in seen:
                continue
            seen.add(s)
            for piece in re.split(split_re, str(s).lower()):
                add(_tokens(piece), "dose_substance")
    for n in EXTRA_NAMES:
        add(_tokens(n), "brief_or_slang")

    voc = (pd.DataFrame(rows, columns=["name", "source"])
           .groupby("name")["source"]
           .agg(lambda s: ";".join(sorted(set(s))))
           .reset_index())
    voc["n_tokens"] = voc["name"].str.split().str.len()
    return voc.sort_values("name").reset_index(drop=True)


class NameMatcher:
    """Greedy longest-match of vocabulary names over word n-grams.

    Each name is looked up in two forms: space-joined tokens ("salvia
    divinorum", "2c b") and squashed ("2cb", "5meodmt"). A sentence n-gram is
    compared in space form when any internal gap contains whitespace, and in
    squashed form when all internal gaps are hyphen, slash, dot or underscore
    (so "2C-B", "2CB", "2c b" and "5-MeO-DMT" all match). Plural "s"/"es"
    forms are accepted. N-grams never span , ; : ! ? or brackets.
    """

    def __init__(self, names):
        self.space, self.squash = {}, {}
        self.max_n = 6  # hyphenated forms ("5-meo-dmt") span more tokens than the name
        for name in names:
            toks = name.split()
            self.max_n = max(self.max_n, len(toks))
            # Reported label: squashed when the name is a code ("2cb",
            # "5meodmt"), otherwise the space form ("salvia divinorum").
            squashed = "".join(toks)
            short = any(len(t) <= 2 or re.search(r"\d", t) for t in toks)
            label = squashed if short else name
            for suf in ("", "s", "es"):
                self.space.setdefault(name + suf, label)
                self.squash.setdefault(squashed + suf, label)

    def find(self, text: str) -> list:
        low = text.lower()
        spans = [(m.start(), m.end(), m.group()) for m in _TOKEN_RE.finditer(low)]
        n_tok = len(spans)
        gaps = [""] + [low[spans[i - 1][1]:spans[i][0]] for i in range(1, n_tok)]
        out = []
        i = 0
        while i < n_tok:
            hit = None
            for n in range(min(self.max_n, n_tok - i), 0, -1):
                inner = gaps[i + 1:i + n]
                if any(_BREAK_GAP_RE.search(g) for g in inner):
                    continue
                toks = [spans[j][2] for j in range(i, i + n)]
                if n == 1 or all(g.strip() == g and g in {"-", "/", ".", "_"} for g in inner):
                    name = self.squash.get("".join(toks))
                    if name is None and n > 1:
                        name = self.space.get(" ".join(toks))
                else:
                    name = self.space.get(" ".join(toks))
                if name is not None:
                    hit = (name, n)
                    break
            if hit is None:
                i += 1
                continue
            name, n = hit
            if name == "acid":
                prev_t = spans[i - 1][2] if i > 0 else ""
                next_t = spans[i + 1][2] if i + 1 < n_tok else ""
                if prev_t in ACID_NOT_LSD_BEFORE or next_t in ACID_NOT_LSD_AFTER:
                    i += 1
                    continue
            out.append(name)
            i += n
        return out


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_eight_class(df: pd.DataFrame, min_domain_sents: int = idc.MIN_DOMAIN_SENTENCES):
    """Eight canonical classes; same exclusions as mainline minus the remap."""
    df = apply_report_classes(df)  # report-level class; drops "Excluded"
    n0 = len(df)
    df = df[~df["exclude_nondrug"]].copy()
    print(f"  Exclude non-drug: -{n0 - len(df):,} sentences")
    n_other = df.loc[df["drug_class"] == "Other", "exp_id"].nunique()
    df = df[df["drug_class"] != "Other"].copy()
    print(f"  Drop Other: -{n_other:,} reports")
    df, report_classes = apply_report_filters(df, min_domain_sents)
    return df, report_classes


def apply_report_filters(df, min_domain_sents=idc.MIN_DOMAIN_SENTENCES):
    """Min domain sentences per report and min reports per class (mainline)."""
    domain_counts = df[df["intero_domain"].isin(INTERO_DOMAINS)].groupby("exp_id").size()
    valid = domain_counts[domain_counts >= min_domain_sents].index
    n_before = df["exp_id"].nunique()
    df = df[df["exp_id"].isin(valid)].copy()
    print(f"  Min {min_domain_sents} domain sentence(s): -{n_before - df['exp_id'].nunique():,} reports")
    report_classes = df.groupby("exp_id")["drug_class"].first()
    counts = report_classes.value_counts()
    small = counts[counts < idc.MIN_CLASS_SIZE].index.tolist()
    if small:
        keep = report_classes[~report_classes.isin(small)].index
        df = df[df["exp_id"].isin(keep)].copy()
        report_classes = report_classes.loc[keep]
        print(f"  Dropped small classes: {small}")
    return df, report_classes


def prob_features(cls_df: pd.DataFrame) -> pd.DataFrame:
    """Same statistics as idc.build_intero_prob_features, from a given frame."""
    g = cls_df.groupby("exp_id")["interoceptive_prob"]
    stats = g.agg(["mean", "std", "max", "median"])
    stats.columns = ["intero_mean", "intero_std", "intero_max", "intero_median"]
    stats["intero_std"] = stats["intero_std"].fillna(0)
    stats["intero_p25"] = g.quantile(0.25)
    stats["intero_p75"] = g.quantile(0.75)
    stats["intero_p90"] = g.quantile(0.90)
    p = cls_df.set_index("exp_id")["interoceptive_prob"]
    for thresh, name in [(0.5, "frac_50"), (0.75, "frac_75"), (0.9, "frac_90")]:
        stats[f"intero_{name}"] = (p >= thresh).groupby(level=0).mean()
    return stats


def build_feature_sets(df, topic_summary, cls_df):
    """The five mainline feature sets, in mainline order and naming."""
    fs = {}
    domain = idc.build_domain_features(df)
    fs["Domain (10d)"] = domain
    topic = idc.build_topic_features(df, topic_summary)
    fs[f"Topic ({topic.shape[1]}d)"] = topic
    common = domain.index.intersection(topic.index)
    comb = pd.concat([domain.loc[common], topic.loc[common]], axis=1)
    fs[f"Domain+Topic ({comb.shape[1]}d)"] = comb
    ip = prob_features(cls_df)
    fs[f"InteroProb ({ip.shape[1]}d)"] = ip
    common_ip = ip.index.intersection(topic.index)
    ipt = pd.concat([ip.loc[common_ip], topic.loc[common_ip]], axis=1)
    fs[f"InteroProb+Topic ({ipt.shape[1]}d)"] = ipt
    for k, v in fs.items():
        print(f"    {k:26s} {v.shape[0]:>6,} reports x {v.shape[1]} features")
    return fs


# ---------------------------------------------------------------------------
# Classification (CV selection, one test evaluation)
# ---------------------------------------------------------------------------

SCORING = ["accuracy", "f1_macro", "balanced_accuracy"]


def _split(X, y):
    return train_test_split(X, y, test_size=idc.TEST_SIZE, stratify=y,
                            random_state=idc.RANDOM_STATE)


def run_variant(name, feature_sets, report_classes, out_dir):
    """CV every (feature set, estimator); test the CV-selected pair once."""
    print(f"\n== Variant: {name} ==")
    present = set(report_classes)
    order = [c for c in DRUG_CLASS_DISPLAY_ORDER if c in present]
    order += sorted(present - set(order))  # only used by the fine-grained replication check
    le = LabelEncoder().fit(order)
    cv = StratifiedKFold(idc.N_CV_FOLDS, shuffle=True, random_state=idc.RANDOM_STATE)

    cv_rows = []
    best = dict(cv_f1=-1.0)
    for feat_name, feat_df in feature_sets.items():
        ids = feat_df.index.intersection(report_classes.index)
        X = feat_df.loc[ids].values.astype(np.float32)
        y = le.transform(report_classes.loc[ids].values)
        X_tr, X_te, y_tr, y_te = _split(X, y)
        set_best = (-1.0, None)
        for model_name, pipe in idc._make_models().items():
            s = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=SCORING, n_jobs=-1)
            row = dict(variant=name, feature_set=feat_name, n_features=X.shape[1],
                       n_reports=len(ids), n_train=len(y_tr), model=model_name,
                       cv_accuracy_mean=s["test_accuracy"].mean(),
                       cv_f1_macro_mean=s["test_f1_macro"].mean(),
                       cv_f1_macro_std=s["test_f1_macro"].std(),
                       cv_bal_acc_mean=s["test_balanced_accuracy"].mean(),
                       cv_bal_acc_std=s["test_balanced_accuracy"].std())
            cv_rows.append(row)
            print(f"  {feat_name:26s} {model_name:20s} CV F1={row['cv_f1_macro_mean']:.3f}"
                  f"+/-{row['cv_f1_macro_std']:.3f}")
            if row["cv_f1_macro_mean"] > set_best[0]:
                set_best = (row["cv_f1_macro_mean"], model_name, row["cv_f1_macro_std"])
        chance = {}
        for strategy in ("stratified", "most_frequent"):
            dummy = DummyClassifier(strategy=strategy, random_state=idc.RANDOM_STATE)
            s = cross_validate(dummy, X_tr, y_tr, cv=cv, scoring=SCORING, n_jobs=-1)
            cv_rows.append(dict(variant=name, feature_set=feat_name, n_features=X.shape[1],
                                n_reports=len(ids), n_train=len(y_tr),
                                model=f"Chance ({strategy})",
                                cv_accuracy_mean=s["test_accuracy"].mean(),
                                cv_f1_macro_mean=s["test_f1_macro"].mean(),
                                cv_f1_macro_std=s["test_f1_macro"].std(),
                                cv_bal_acc_mean=s["test_balanced_accuracy"].mean(),
                                cv_bal_acc_std=s["test_balanced_accuracy"].std()))
            chance[strategy] = s["test_f1_macro"].mean()
        if set_best[0] > best["cv_f1"]:
            best = dict(cv_f1=set_best[0], cv_sd=set_best[2], model=set_best[1],
                        feat=feat_name, n_reports=len(ids),
                        chance=chance["stratified"], data=(X_tr, X_te, y_tr, y_te))

    # The single test-set evaluation for this variant.
    X_tr, X_te, y_tr, y_te = best["data"]
    pipe = idc._make_models()[best["model"]]
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    k = len(order)
    test = dict(
        test_n=len(y_te),
        test_accuracy=accuracy_score(y_te, y_pred),
        test_f1_macro=f1_score(y_te, y_pred, average="macro"),
        test_bal_acc=balanced_accuracy_score(y_te, y_pred),
    )
    print(f"  >> Selected {best['feat']} + {best['model']}: CV F1={best['cv_f1']:.3f}, "
          f"test F1={test['test_f1_macro']:.3f}, bal acc={test['test_bal_acc']:.3f}")

    # Confusion matrix and per-class metrics in display order.
    disp_idx = le.transform(order)
    cm = confusion_matrix(y_te, y_pred, labels=disp_idx)
    cr = classification_report(y_te, y_pred, labels=disp_idx, target_names=order,
                               output_dict=True, zero_division=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cv_rows).to_csv(out_dir / f"cv_results_{name}.csv", index=False)
    pd.DataFrame(cm, index=order, columns=order).rename_axis("true").to_csv(
        out_dir / f"confusion_counts_{name}.csv")
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    pd.DataFrame(cm_norm, index=order, columns=order).rename_axis("true").round(4).to_csv(
        out_dir / f"confusion_rownorm_{name}.csv")
    pd.DataFrame(cr).T.to_csv(out_dir / f"classification_report_{name}.csv")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    idc.fig_confusion(cm, order, best["feat"], best["model"], fig_dir)
    idc.fig_cv_comparison(cv_rows, fig_dir)
    idc.fig_class_f1(cr, order, best["feat"], fig_dir)
    for old, new in [("fig2_confusion_matrix", f"confusion_{name}"),
                     ("fig1_cv_comparison", f"cv_comparison_{name}"),
                     ("fig3_class_f1", f"class_f1_{name}")]:
        for ext in ("png", "pdf"):
            src = fig_dir / f"{old}.{ext}"
            dst = fig_dir / f"{new}.{ext}"
            if dst.exists():
                dst.unlink()
            src.rename(dst)

    per_class = {c: cr[c]["f1-score"] for c in order}
    return dict(
        variant=name, n_reports=int(len(report_classes)), n_classes=k,
        n_reports_selected_set=int(best["n_reports"]), test_n=test["test_n"],
        chance_f1_stratified=best["chance"],
        cv_f1_macro_mean=best["cv_f1"], cv_f1_macro_sd=best["cv_sd"],
        test_f1_macro=test["test_f1_macro"], test_accuracy=test["test_accuracy"],
        balanced_accuracy=test["test_bal_acc"],
        ratio_f1_to_chance=test["test_f1_macro"] / best["chance"],
        bal_acc_ratio_to_uniform=test["test_bal_acc"] * k,
        selected_feature_set=best["feat"], selected_estimator=best["model"],
    ), per_class


def mainline_row():
    """Mainline fine-grained-decoding numbers, copied from results/decoding (not rerun)."""
    cfg = json.loads((MAINLINE_DIR / "config.json").read_text())
    cvr = pd.read_csv(MAINLINE_DIR / "metrics" / "cv_results.csv")
    tr = pd.read_csv(MAINLINE_DIR / "metrics" / "test_results.csv")
    feat, model = cfg["best_feature_set"], cfg["best_model"]
    sel = cvr[(cvr.feature_set == feat) & (cvr.model == model)].iloc[0]
    ch = cvr[(cvr.feature_set == feat) & (cvr.model == "Chance (stratified)")].iloc[0]
    t = tr[tr.feature_set == feat].iloc[0]
    k = len(pd.read_csv(MAINLINE_DIR / "metrics" / "confusion_matrix.csv", index_col=0))
    cm = pd.read_csv(MAINLINE_DIR / "metrics" / "confusion_matrix.csv", index_col=0)
    return dict(
        variant="mainline_fine", n_reports=cfg["n_reports"], n_classes=k,
        n_reports_selected_set=np.nan, test_n=int(cm.values.sum()),
        chance_f1_stratified=ch["cv_f1_macro_mean"],
        cv_f1_macro_mean=sel["cv_f1_macro_mean"], cv_f1_macro_sd=sel["cv_f1_macro_std"],
        test_f1_macro=t["test_f1_macro"], test_accuracy=t["test_accuracy"],
        balanced_accuracy=t["test_balanced_acc"],
        ratio_f1_to_chance=t["test_f1_macro"] / ch["cv_f1_macro_mean"],
        bal_acc_ratio_to_uniform=t["test_balanced_acc"] * k,
        selected_feature_set=feat, selected_estimator=model,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    topic_summary = pd.read_csv(idc.TOPIC_SUMMARY_PATH)

    print("Loading interoceptive sentences ...")
    cols = ["exp_id", "sentence_id", "drug_key", "drug_class", "exclude_nondrug",
            "intero_domain", "topic", "substance", "dose_substances_unique"]
    full = pd.read_parquet(idc.INPUT_PATH, columns=cols)
    df, report_classes = load_eight_class(full)
    print(f"  Eight-class sample: {len(report_classes):,} reports, {len(df):,} sentences")

    counts = report_classes.value_counts().reindex(DRUG_CLASS_DISPLAY_ORDER)
    print(counts.to_string())

    print("Loading sentence scores (all sentences) ...")
    cls_all = pd.read_parquet(idc.CLASSIFIED_PATH,
                              columns=["exp_id", "sentence_id", "interoceptive_prob"])
    cls_df = cls_all[cls_all["exp_id"].isin(set(report_classes.index))]

    # Guard: the local score summaries equal the mainline function's output.
    ref = idc.build_intero_prob_features(report_classes.index)
    mine = prob_features(cls_df[["exp_id", "interoceptive_prob"]])
    assert np.allclose(ref.loc[mine.index].values, mine.values, equal_nan=True)

    # ---- 1. Eight-class, unmasked ---------------------------------------
    print("\n-- Features: eight-class --")
    fs_unmasked = build_feature_sets(df, topic_summary, cls_df)
    summary, per_class = [mainline_row()], {}
    row, pc = run_variant("eight_class", fs_unmasked, report_classes, OUT_DIR)
    summary.append(row)
    per_class["eight_class"] = pc

    # ---- 2. Name masking -------------------------------------------------
    print("\n-- Substance-name masking --")
    meta = full[["exp_id", "drug_key", "substance", "dose_substances_unique"]] \
        .drop_duplicates("exp_id")
    voc = build_name_vocabulary(meta)
    voc.to_csv(OUT_DIR / "name_vocabulary.csv", index=False)
    print(f"  Vocabulary: {len(voc):,} names")
    matcher = NameMatcher(voc["name"])

    # Sentence text is read here, used for matching only, and discarded.
    text = pd.read_parquet(idc.INPUT_PATH, columns=["exp_id", "sentence_id", "sentence"])
    key = df[["exp_id", "sentence_id"]]
    text = key.merge(text, on=["exp_id", "sentence_id"], how="left")
    assert len(text) == len(df) and text["sentence"].notna().all()
    hits = [matcher.find(s) for s in text["sentence"].values]
    del text
    flag = np.array([len(h) > 0 for h in hits])
    name_counts = Counter(n for h in hits for n in set(h))
    pd.DataFrame(name_counts.most_common(), columns=["name", "n_sentences"]).to_csv(
        OUT_DIR / "name_match_counts.csv", index=False)

    df = df.assign(_named=flag)
    masked_df = df[~df["_named"]].drop(columns="_named")
    removed_keys = df.loc[df["_named"], ["exp_id", "sentence_id"]]

    masked_df, rc_masked = apply_report_filters(masked_df)
    rm = removed_keys.assign(_rm=True)
    cls_masked = cls_df.merge(rm, on=["exp_id", "sentence_id"], how="left")
    cls_masked = cls_masked[cls_masked["_rm"].isna()].drop(columns="_rm")
    cls_masked = cls_masked[cls_masked["exp_id"].isin(set(rc_masked.index))]

    # Removal accounting (counts only)
    mask_rows = []
    for cls in DRUG_CLASS_DISPLAY_ORDER + ["All"]:
        sub = df if cls == "All" else df[df["exp_id"].map(report_classes) == cls]
        rep_all = sub["exp_id"].nunique()
        rep_hit = sub.loc[sub["_named"], "exp_id"].nunique()
        rep_kept = (rc_masked == cls).sum() if cls != "All" else len(rc_masked)
        mask_rows.append(dict(
            drug_class=cls,
            sentences=len(sub), sentences_removed=int(sub["_named"].sum()),
            pct_sentences_removed=100 * sub["_named"].mean(),
            domain_sentences=int(sub["intero_domain"].isin(INTERO_DOMAINS).sum()),
            domain_sentences_removed=int((sub["_named"] & sub["intero_domain"].isin(INTERO_DOMAINS)).sum()),
            reports=rep_all, reports_with_any_removed=rep_hit,
            reports_dropped=rep_all - int(rep_kept),
            pct_reports_dropped=100 * (rep_all - int(rep_kept)) / rep_all,
        ))
    mask_summary = pd.DataFrame(mask_rows)
    mask_summary.round(2).to_csv(OUT_DIR / "mask_removal_summary.csv", index=False)
    print(mask_summary.round(2).to_string(index=False))

    print("\n-- Features: eight-class, name-masked --")
    fs_masked = build_feature_sets(masked_df, topic_summary, cls_masked)
    row, pc = run_variant("eight_class_masked", fs_masked, rc_masked, OUT_DIR)
    summary.append(row)
    per_class["eight_class_masked"] = pc

    # Control: unmasked features on exactly the masked report set.
    print("\n-- Control: unmasked features, masked report set --")
    fs_ctrl = {k: v.loc[v.index.intersection(rc_masked.index)] for k, v in fs_unmasked.items()}
    row, pc = run_variant("eight_class_masked_set_unmasked", fs_ctrl, rc_masked, OUT_DIR)
    summary.append(row)
    per_class["eight_class_masked_set_unmasked"] = pc

    # ---- Outputs ---------------------------------------------------------
    cc = pd.DataFrame({
        "drug_class": DRUG_CLASS_DISPLAY_ORDER,
        "n_reports_eight_class": [int((report_classes == c).sum()) for c in DRUG_CLASS_DISPLAY_ORDER],
        "n_reports_masked": [int((rc_masked == c).sum()) for c in DRUG_CLASS_DISPLAY_ORDER],
    })
    cc.to_csv(OUT_DIR / "class_counts.csv", index=False)
    pcf = pd.DataFrame(per_class).rename_axis("drug_class").reset_index()
    pcf.round(4).to_csv(OUT_DIR / "per_class_f1.csv", index=False)

    sm = pd.DataFrame(summary)
    num = sm.select_dtypes("number").columns
    sm[num] = sm[num].round(4)
    sm.to_csv(OUT_DIR / "summary.csv", index=False)
    print("\n", sm.to_string(index=False))

    run_info = dict(
        command=".venv/Scripts/python.exe src/analysis/revision/decoding_variants.py",
        selection="training-set 5-fold CV macro-F1 (estimator within set, then set); "
                  "test set evaluated once per variant",
        test_size=idc.TEST_SIZE, n_cv_folds=idc.N_CV_FOLDS, random_state=idc.RANDOM_STATE,
        min_domain_sentences=idc.MIN_DOMAIN_SENTENCES, min_class_size=idc.MIN_CLASS_SIZE,
        vocabulary_size=int(len(voc)),
        sentences_eight_class=int(len(df)),
        sentences_removed=int(flag.sum()),
        elapsed_seconds=round(time.time() - t0, 1),
    )
    (OUT_DIR / "run_info.json").write_text(json.dumps(run_info, indent=2))
    print(f"\nDone in {time.time() - t0:.0f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
