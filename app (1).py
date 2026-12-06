# -*- coding: utf-8 -*-
"""
Smart Medicine Recognition & Drug Safety Assistant - Streamlit app
UI theme: Soft Wellness (lavender / teal, rounded cards)

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import html as _html
import json
import pickle
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st
from rapidfuzz import fuzz, process


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

if (BASE_DIR / "medicine_project" / "models").exists():
    MODEL_DIR = BASE_DIR / "medicine_project" / "models"
else:
    MODEL_DIR = BASE_DIR / "models"

MAX_SIDE = 1600


# ============================================================
# 2. TEXTS
# ============================================================

TXT = {
    "ar": {
        "title": "مساعد التعرف على الدواء وسلامة الاستخدام",
        "sub": "صوّر علبة الدواء وهيطلعلك اسمه ومادته الفعالة والتفاعلات والتحذيرات.",
        "disclaimer": "هذا التطبيق للمساعدة فقط وليس بديلاً عن الطبيب أو الصيدلي. راجع النشرة الداخلية للدواء.",
        "lang": "اللغة / Language",
        "meds": "أدويتي الحالية",
        "meds_help": "اكتب اسم كل دواء في سطر (مثال: MARIVAN)",
        "conds": "حالتي الصحية",
        "tab_scan": "تصوير العلبة",
        "tab_manual": "البحث بالاسم",
        "upload": "ارفع صورة العلبة",
        "camera": "أو التقط صورة بالكاميرا",
        "reading": "جارٍ قراءة العلبة...",
        "not_rec": "ما قدرتش أتعرف على الدواء. جرّب صورة أوضح من الأمام، أو ابحث بالاسم.",
        "drug": "الدواء",
        "ingredients": "المادة الفعالة",
        "group": "المجموعة العلاجية",
        "group_nn": "(متوقعة بالشبكة العصبية)",
        "route": "طريقة الاستخدام",
        "maker": "الشركة المصنّعة",
        "price": "السعر",
        "conf": "درجة التطابق",
        "variant_warn": "النسخة المحددة من الدواء غير مؤكدة من الصورة. تأكد من العلبة. نسخ قريبة:",
        "inter": "التفاعلات الدوائية",
        "no_inter": "لا توجد تفاعلات معروفة مع أدويتك الحالية في قاعدة DDInter.",
        "no_meds": "أضف أدويتك الحالية من القائمة الجانبية لفحص التفاعلات.",
        "unknown_meds": "لم أتعرف على هذه الأدوية: ",
        "warn": "تحذيرات حسب حالتك الصحية (من لصاقة openFDA)",
        "no_warn": "لم يتم العثور على ذكر لحالاتك في لصاقة الدواء. هذا لا يعني أن الدواء آمن لك.",
        "no_conds": "اختر حالتك الصحية من القائمة الجانبية لعرض التحذيرات.",
        "ocr": "النص المقروء من العلبة",
        "manual": "اكتب اسم الدواء",
        "not_found": "مفيش دواء بالاسم ده في القاعدة.",
        "privacy": "الصور تُعالج على جهازك. يُرسل فقط اسم المادة الفعالة إلى openFDA.",
        "missing": "ملفات النماذج ناقصة في المجلد models/: ",
        "egp": "جنيه",
        "section": "القسم",
    },

    "en": {
        "title": "Smart Medicine Recognition & Drug Safety Assistant",
        "sub": "Photograph a medicine box to get its name, active ingredient, interactions and warnings.",
        "disclaimer": "For information only - not a substitute for a doctor or pharmacist. Read the leaflet inside the box.",
        "lang": "Language / اللغة",
        "meds": "My current medicines",
        "meds_help": "One medicine per line (e.g. MARIVAN)",
        "conds": "My health conditions",
        "tab_scan": "Scan a box",
        "tab_manual": "Search by name",
        "upload": "Upload a photo of the box",
        "camera": "or take a photo",
        "reading": "Reading the box...",
        "not_rec": "Could not recognise the medicine. Try a clearer front-facing photo, or search by name.",
        "drug": "Medicine",
        "ingredients": "Active ingredient",
        "group": "Therapeutic group",
        "group_nn": "(predicted by the neural network)",
        "route": "Route",
        "maker": "Manufacturer",
        "price": "Price",
        "conf": "Match score",
        "variant_warn": "The exact variant could not be confirmed from the photo. Check the box. Similar products:",
        "inter": "Drug-drug interactions",
        "no_inter": "No known interactions with your current medicines in DDInter.",
        "no_meds": "Add your current medicines in the sidebar to check interactions.",
        "unknown_meds": "Not recognised: ",
        "warn": "Warnings for your conditions (openFDA label)",
        "no_warn": "Your conditions are not mentioned in the label. This does not mean the medicine is safe for you.",
        "no_conds": "Pick your conditions in the sidebar to see warnings.",
        "ocr": "Text read from the box",
        "manual": "Type the medicine name",
        "not_found": "No medicine with that name in the database.",
        "privacy": "Photos are processed on this machine. Only the ingredient name is sent to openFDA.",
        "missing": "Missing model files in models/: ",
        "egp": "EGP",
        "section": "Section",
    },
}


COND_AR = {
    "pregnancy": "الحمل",
    "breastfeeding": "الرضاعة",
    "kidney disease": "أمراض الكلى",
    "liver disease": "أمراض الكبد",
    "asthma": "الربو",
    "hypertension": "ضغط الدم المرتفع",
    "diabetes": "السكري",
    "heart disease": "أمراض القلب",
    "peptic ulcer": "قرحة المعدة",
    "glaucoma": "الجلوكوما",
    "epilepsy": "الصرع",
}

LEVEL_ICON = {
    "Major": "🔴",
    "Moderate": "🟠",
    "Minor": "🟡",
    "Unknown": "⚪",
}


# ============================================================
# 3. STATIC KNOWLEDGE
# ============================================================

FORM_WORDS = {
    "TAB", "TABS", "TABLET", "TABLETS", "F.C.TABS", "F.C.TAB",
    "F.C.T", "CAP", "CAPS", "CAPSULE", "CAPSULES", "SYRUP",
    "SYR", "SUSP", "SUSP.", "SUSPENSION", "CREAM", "GEL",
    "OINT", "OINT.", "OINTMENT", "LOTION", "DROPS", "DROP",
    "AMP", "AMP.", "AMPS", "AMPOULE", "AMPOULES", "VIAL",
    "VIALS", "INJ", "INJ.", "INJECTION", "SACHET", "SACHETS",
    "SACHETS.", "SPRAY", "SUPP", "SUPP.", "SUPPOSITORIES",
    "EFF", "EFF.", "EFFERVESCENT", "GRANULES", "POWDER",
    "PWD", "SOLUTION", "SOL", "SOL.", "EYE", "EAR", "NASAL",
    "ORAL", "TOPICAL", "SHAMPOO", "SOAP", "WASH", "SERUM",
    "PATCH", "INHALER", "VAG", "VAGINAL", "CHEWABLE",
    "LOZENGES", "MOUTHWASH", "EMULGEL", "ORODISPERSIBLE",
    "S.R.", "SR", "XR", "ER", "M.R.",
}

SEVERITY = {
    "Major": 3,
    "Moderate": 2,
    "Minor": 1,
    "Unknown": 0,
}

SYNONYMS = {
    "paracetamol": "acetaminophen",
    "salbutamol": "albuterol",
    "adrenaline": "epinephrine",
    "noradrenaline": "norepinephrine",
    "frusemide": "furosemide",
    "glibenclamide": "glyburide",
    "lignocaine": "lidocaine",
    "hyoscine butylbromide": "butylscopolamine",
    "hyoscine": "scopolamine",
    "co-trimoxazole": "sulfamethoxazole",
    "rifampicin": "rifampin",
    "ciclosporin": "cyclosporine",
    "isoprenaline": "isoproterenol",
    "thyroxine": "levothyroxine",
    "pethidine": "meperidine",
    "mesalazine": "mesalamine",
    "esomeprazole magnesium": "esomeprazole",
}

SALT_WORDS = (
    r"\b(HYDROCHLORIDE|HCL|SODIUM|POTASSIUM|CALCIUM|MAGNESIUM|BESYLATE|BESILATE|MALEATE|TARTRATE|"
    r"SUCCINATE|CITRATE|SULPHATE|SULFATE|PHOSPHATE|MESYLATE|FUMARATE|ACETATE|TRIHYDRATE|DIHYDRATE|"
    r"MONOHYDRATE|HYDROBROMIDE|BROMIDE|NITRATE|DIPROPIONATE|PROPIONATE)\b"
)

CONDITION_KEYWORDS = {
    "pregnancy": ["pregnan", "fetal", "fetus"],
    "breastfeeding": ["lactation", "breastfeed", "breast-feed", "breast feed", "nursing"],
    "kidney disease": ["renal", "kidney"],
    "liver disease": ["hepatic", "liver"],
    "asthma": ["asthma", "bronchospasm"],
    "hypertension": ["hypertension", "blood pressure"],
    "diabetes": ["diabet", "glucose", "hypoglyc"],
    "heart disease": ["cardiac", "heart failure", "heart disease", "arrhythm", "myocardial"],
    "peptic ulcer": ["ulcer", "gastrointestinal bleeding", "stomach bleeding"],
    "glaucoma": ["glaucoma"],
    "epilepsy": ["seizure", "epilep"],
}

FDA_FIELDS = [
    "indications_and_usage", "boxed_warning", "contraindications",
    "warnings_and_cautions", "warnings", "precautions",
    "use_in_specific_populations", "pregnancy",
    "pregnancy_or_breast_feeding", "nursing_mothers",
    "do_not_use", "ask_doctor", "ask_doctor_or_pharmacist",
    "stop_use", "when_using", "drug_interactions", "adverse_reactions",
]

SEARCH_FIELDS = [
    "boxed_warning", "contraindications", "warnings_and_cautions",
    "warnings", "precautions", "use_in_specific_populations",
    "pregnancy", "pregnancy_or_breast_feeding", "nursing_mothers",
    "do_not_use", "ask_doctor", "ask_doctor_or_pharmacist", "stop_use",
]

FDA_MAX_CHARS = 12000

OCR_FIX = str.maketrans({
    "0": "O",
    "1": "I",
    "5": "S",
    "8": "B",
    "|": "I",
})

STOP = {
    "TABLET", "TABLETS", "TAB", "TABS", "CAPSULE", "CAPSULES",
    "CAP", "CAPS", "FILM", "COATED", "ORAL", "STRIP", "STRIPS",
    "PACK", "BOX", "STORE", "KEEP", "CHILDREN", "READ", "LEAFLET",
    "MG", "GM", "ML", "EXP", "MFG", "BATCH", "PRICE", "MADE",
    "EGYPT", "DOSAGE", "USE", "USES", "WARNING", "WARNINGS",
    "NEW", "THE", "AND", "FOR", "WITH", "FORMULATION", "FORMIULATION",
}

_NOISE = FORM_WORDS | {"F", "C", "MG", "GM", "ML", "G", "N", "A", "TAB", "TABS"}


# ============================================================
# 4. TEXT HELPERS
# ============================================================

def _fix_word(w):
    letters = sum(ch.isalpha() for ch in w)
    return w.translate(OCR_FIX) if letters >= max(3, len(w) - 2) else w


def _clean_ocr(t):
    t = str(t).upper()
    t = re.sub(r"[^A-Z0-9؀-ۿ\s\-+|]", " ", t)
    return " ".join(_fix_word(w) for w in t.split()).strip()


def _ing_words(s):
    return {w for w in re.findall(r"[A-Z]{6,}", str(s).upper())}


def _toks(s):
    s = re.sub(
        r"([A-Z؀-ۿ])(\d)",
        r"\1 \2",
        re.sub(r"(\d)([A-Z؀-ۿ])", r"\1 \2", str(s).upper())
    )
    return set(re.sub(r"[^A-Z0-9؀-ۿ ]", " ", s).split())


def _sig(name):
    return " ".join(sorted(
        t for t in _toks(name) - _NOISE if not t.isdigit()
    ))


# ============================================================
# 5. MODEL LOADING
# ============================================================

REQUIRED = [
    "drugs_clean.pkl",
    "ddi_lookup.pkl",
    "yolo_best.pt",
]


@st.cache_resource(show_spinner=False)
def load_tables():

    drugs = pd.read_pickle(
        MODEL_DIR / "drugs_clean.pkl"
    ).reset_index(drop=True)

    drugs["_first"] = drugs["brand"].str.split().str[0]

    with open(MODEL_DIR / "ddi_lookup.pkl", "rb") as f:
        ddi_lookup = pickle.load(f)

    ddi_names = sorted({
        n for k in ddi_lookup for n in k
    })

    ar_map = (
        drugs.assign(
            ar=drugs.commercial_name_ar.astype(str).str.strip()
        )
        .groupby("ar")["brand"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )

    ing_vocab = sorted(
        {
            w
            for ings in drugs.ingredients
            for i in ings
            for w in _ing_words(re.sub(r"\(.*?\)", " ", i))
        }
        |
        {
            w
            for ings in drugs.ingredients
            for i in ings
            for w in _ing_words(i)
        }
    )

    df_count = Counter(
        t
        for n in drugs.commercial_name_en
        for t in _toks(n) - _NOISE
    )

    T = dict(
        drugs=drugs,
        ddi_lookup=ddi_lookup,
        ddi_names=ddi_names,
        ddi_lookup_names=set(ddi_names),
        brand_en=drugs.groupby("brand").size().index.tolist(),
        ar_map=ar_map,
        brand_ar=list(ar_map.keys()),
        first_words=sorted(set(drugs["_first"].dropna())),
        family=drugs.groupby("_first")["brand"].agg(
            lambda s: s.value_counts().index.tolist()
        ).to_dict(),
        ING_VOCAB=ing_vocab,
        brand_ings=drugs.groupby("brand")["ingredients"].agg(
            lambda s: {
                w for ings in s for i in ings for w in _ing_words(i)
            }
        ).to_dict(),
        _df=df_count,
        vec=None,
        le=None,
        group_cfg=None,
    )

    try:
        with open(MODEL_DIR / "group_vectorizer.pkl", "rb") as f:
            T["vec"] = pickle.load(f)

        with open(MODEL_DIR / "group_labels.pkl", "rb") as f:
            T["le"] = pickle.load(f)

        with open(MODEL_DIR / "group_mlp_config.json") as f:
            T["group_cfg"] = json.load(f)

    except Exception:
        T["vec"] = None
        T["le"] = None
        T["group_cfg"] = None

    return T


@st.cache_resource(show_spinner=False)
def load_group_model():

    try:
        import torch
        import torch.nn as nn

        T = load_tables()
        cfg = T["group_cfg"]

        if cfg is None:
            return None

        class GroupMLP(nn.Module):

            def __init__(self, n_in, n_out, h1=512, h2=256, p=0.4):
                super().__init__()

                self.net = nn.Sequential(
                    nn.Linear(n_in, h1),
                    nn.BatchNorm1d(h1),
                    nn.ReLU(),
                    nn.Dropout(p),

                    nn.Linear(h1, h2),
                    nn.BatchNorm1d(h2),
                    nn.ReLU(),
                    nn.Dropout(p),

                    nn.Linear(h2, n_out),
                )

            def forward(self, x):
                return self.net(x)

        model = GroupMLP(
            cfg["n_in"],
            cfg["n_out"]
        )

        model.load_state_dict(
            torch.load(
                MODEL_DIR / "group_mlp.pt",
                map_location="cpu"
            )
        )

        model.eval()

        return model, torch

    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_detector():
    from ultralytics import YOLO
    return YOLO(str(MODEL_DIR / "yolo_best.pt"))


@st.cache_resource(show_spinner=False)
def load_ocr():

    import easyocr

    try:
        import torch
        gpu = torch.cuda.is_available()
    except Exception:
        gpu = False

    return easyocr.Reader(
        ["en", "ar"],
        gpu=gpu,
        verbose=False
    )


@st.cache_resource(show_spinner=False)
def _fda_store():
    return {}


def _bind_tables():
    globals().update(load_tables())


# ============================================================
# 6. MEDICINE MATCHING
# ============================================================

def ocr_ingredients(ocr_lines):

    found = set()

    for tok in re.findall(
        r"[A-Z]{6,}",
        " ".join(_clean_ocr(l) for l in ocr_lines)
    ):

        m = process.extractOne(
            tok,
            ING_VOCAB,
            scorer=fuzz.ratio,
            score_cutoff=88
        )

        if m:
            found.add(m[0])

    return found


def candidate_strings(ocr_lines):

    lines = [_clean_ocr(l) for l in ocr_lines]
    lines = [l for l in lines if len(l) >= 3]

    cands = {}

    def add(c, rank):
        if len(c) >= 3 and c not in STOP:
            cands[c] = min(rank, cands.get(c, 99))

    for k, line in enumerate(lines):

        add(line, k)

        words = line.split()

        add(words[0], k)
        add(" ".join(words[:2]), k)

        if k + 1 < len(lines):
            add(line + " " + lines[k + 1], k)

    return cands


def _score_candidates(ocr_lines):

    ings = ocr_ingredients(ocr_lines)
    best = {}

    for cand, rank in candidate_strings(ocr_lines).items():

        is_ar = bool(re.search(r"[؀-ۿ]", cand))
        hits = []

        pool = brand_ar if is_ar else brand_en

        for name, sc, _ in process.extract(
            cand,
            pool,
            scorer=fuzz.ratio,
            limit=5,
            score_cutoff=80
        ):

            hits.append((
                ar_map[name] if is_ar else name,
                sc
            ))

        if not is_ar and " " not in cand and len(cand) >= 5:

            m = process.extractOne(
                cand,
                first_words,
                scorer=fuzz.ratio,
                score_cutoff=88
            )

            if m:
                for b in family[m[0]]:
                    hits.append((b, m[1] * 0.97))

        for brand, base in hits:

            adj = (
                base
                + 0.3 * min(len(cand), 20)
                - (8 if len(cand) < 5 else 0)
                - min(rank * 8, 24)
            )

            if ings & brand_ings.get(brand, set()):
                adj += 15

            if brand not in best or adj > best[brand][0]:
                best[brand] = (adj, cand, base)

    return sorted(
        ((b, *v) for b, v in best.items()),
        key=lambda x: -x[1]
    )


def _w(t):
    return min(
        9.0,
        float(np.log(len(drugs) / (1 + _df.get(t, 0))))
    )


def _hit(t, ctx):

    toks, compact, joined, cache = ctx

    if t not in cache:

        ok = (
            t in toks
            or (
                len(t) >= 4
                and (t in compact or t in joined)
            )
        )

        if not ok and len(t) >= 5:
            ok = process.extractOne(
                t,
                toks,
                scorer=fuzz.ratio,
                score_cutoff=82
            ) is not None

        cache[t] = ok

    return cache[t]


def _row_score(row, ctx):

    sc = (
        -3.0
        if "(N/A)" in row.commercial_name_en
        else 0.0
    )

    for name in (
        row.commercial_name_en,
        row.commercial_name_ar
    ):

        for t in _toks(name) - _NOISE:

            if t.isdigit():
                sc += 4 if t in ctx[0] else 0

            elif len(t) >= 3:
                sc += _w(t) if _hit(t, ctx) else -0.5 * _w(t)

    return sc


def match_drug(ocr_lines, min_score=85):

    ranked = _score_candidates(ocr_lines)

    if not ranked or ranked[0][3] < min_score:
        return None

    brand, _, cand, score = ranked[0]

    rows = drugs[drugs.brand == brand]

    if " " not in cand:

        fam = drugs[
            drugs["_first"] == brand.split()[0]
        ]

        if len(fam):
            rows = fam

    full = " ".join(
        _clean_ocr(l) for l in ocr_lines
    )

    toks = _toks(full)

    ctx = (
        toks,
        re.sub(r"[^A-Z0-9؀-ۿ]", "", full),
        {
            a + b
            for a in toks
            for b in toks
            if a != b and len(a) >= 2 and len(b) >= 2
        },
        {},
    )

    scored = sorted(
        (
            (_row_score(r, ctx), i)
            for i, r in rows.iterrows()
        ),
        key=lambda x: (
            -x[0],
            len(drugs.loc[x[1], "commercial_name_en"])
        )
    )

    rec = drugs.loc[scored[0][1]].to_dict()

    need = {
        t
        for t in _toks(rec["commercial_name_en"]) - _NOISE
        if not t.isdigit() and len(t) >= 3
    } - {brand.split()[0]}

    rec["variant_confirmed"] = all(
        _hit(t, ctx) for t in need
    )

    rec["match_score"] = round(score, 1)
    rec["matched_text"] = cand

    seen = {_sig(rec["commercial_name_en"])}
    alts = []

    for _, i in scored[1:]:

        n = drugs.loc[i, "commercial_name_en"]

        if _sig(n) not in seen:
            seen.add(_sig(n))
            alts.append(n)

        if len(alts) == 3:
            break

    rec["alternatives"] = alts

    return rec


def find_drug(name):
    return match_drug([name], min_score=80)


# ============================================================
# 7. GROUP CLASSIFIER, INTERACTIONS AND FDA
# ============================================================

def predict_group(text, k=3):

    gm = load_group_model()

    if gm is None or vec is None or le is None:
        return []

    model, torch = gm

    x = torch.tensor(
        vec.transform([str(text).upper()]).toarray(),
        dtype=torch.float32
    )

    with torch.no_grad():
        p = model(x).softmax(1).numpy()[0]

    idx = np.argsort(-p)[:k]

    return [
        (le.classes_[i], float(p[i]))
        for i in idx
    ]


def to_ddinter_name(ingredient, cutoff=92):

    s = str(ingredient).upper()

    aliases = re.findall(r"\(([^)]+)\)", s)
    base = re.sub(r"\(.*?\)", " ", s)

    out = []

    for name in [base] + aliases:

        n = re.sub(
            r"\d+(\.\d+)?\s*(MG|GM|G|MCG|IU|ML|%|MILLION|BILLION)?\b",
            " ",
            name
        )

        n = re.sub(SALT_WORDS, " ", n)
        n = re.sub(r"\s+", " ", n).strip().lower()
        n = SYNONYMS.get(n, n)

        if not n:
            continue

        if n in ddi_lookup_names:
            return n

        out.append(n)

    for n in out:

        m = process.extractOne(
            n,
            ddi_names,
            scorer=fuzz.ratio,
            score_cutoff=cutoff
        )

        if m:
            return m[0]

    return None


def check_interactions(drug_records):

    items = []

    for d in drug_records:

        for ing in d["ingredients"]:

            dn = to_ddinter_name(ing)

            if dn:
                items.append((d["brand"], ing, dn))

    found = []

    for i in range(len(items)):

        for j in range(i + 1, len(items)):

            (b1, i1, n1) = items[i]
            (b2, i2, n2) = items[j]

            if b1 == b2:
                continue

            lvl = ddi_lookup.get(
                frozenset((n1, n2))
            )

            if lvl:

                found.append({
                    "drug_1": b1,
                    "ingredient_1": i1,
                    "drug_2": b2,
                    "ingredient_2": i2,
                    "level": lvl,
                    "severity": SEVERITY.get(lvl, 0),
                })

    res = pd.DataFrame(found)

    if len(res):
        return (
            res.sort_values("severity", ascending=False)
            .drop_duplicates()
        )

    return res


def _norm_generic(name):

    n = re.sub(SALT_WORDS, " ", str(name).upper())

    return re.sub(
        r"\s+",
        " ",
        n
    ).strip(" ,").lower()


def _is_single(label, g):

    names = label.get(
        "openfda", {}
    ).get("generic_name", [])

    return (
        bool(names)
        and {_norm_generic(n) for n in names} == {g}
    )


def fda_label(generic):

    g = generic.lower()
    cache = _fda_store()

    if g in cache:
        return cache[g]

    try:

        r = requests.get(
            "https://api.fda.gov/drug/label.json",
            params={
                "search": f'openfda.generic_name:"{g}"',
                "limit": 10
            },
            timeout=20
        )

        results = (
            r.json().get("results", [])
            if r.ok else []
        )

        ok = r.ok or r.status_code == 404

    except Exception:

        results = []
        ok = False

    labels = [
        d for d in results
        if _is_single(d, g)
    ]

    lab = {}

    for f in FDA_FIELDS:

        for d in labels:

            if d.get(f):
                lab[f] = " ".join(d[f])[:FDA_MAX_CHARS]
                break

    if ok:
        cache[g] = lab

    return lab


def _snippet(text, kw, width=160):

    i = text.lower().find(kw)

    if i < 0:
        return ""

    return (
        "..."
        + text[
            max(0, i - width // 2):
            i + width
        ].strip()
        + "..."
    )


def disease_warnings(drug_record, user_conditions):

    out = []

    for ing in drug_record["ingredients"]:

        generic = (
            to_ddinter_name(ing)
            or re.sub(r"\(.*?\)|\d.*", "", ing).strip().lower()
        )

        lab = fda_label(generic)

        if not lab:

            out.append({
                "ingredient": ing,
                "condition": "-",
                "section": "NO LABEL",
                "evidence": "",
            })

            continue

        for cond in user_conditions:

            hit = None

            for kw in CONDITION_KEYWORDS.get(
                cond.lower(),
                [cond.lower()]
            ):

                for field in SEARCH_FIELDS:

                    if (
                        field in lab
                        and kw in lab[field].lower()
                    ):

                        hit = (
                            field,
                            _snippet(lab[field], kw)
                        )

                        break

                if hit:
                    break

            if hit:

                out.append({
                    "ingredient": ing,
                    "condition": cond,
                    "section": hit[0],
                    "evidence": hit[1],
                })

    return pd.DataFrame(out)


def build_report(drug, current_meds, conditions):

    group = drug.get("group")
    src = "database"

    if (
        pd.isna(group)
        and isinstance(drug.get("scientific_name"), str)
    ):

        top3 = predict_group(
            drug["scientific_name"]
        )

        if top3:
            group = top3[0][0]
            src = "nn"

    others = []
    unknown = []

    for m in current_meds:

        d = find_drug(m)

        if d:
            others.append(d)
        else:
            unknown.append(m)

    return {
        "drug": drug,
        "group": group,
        "group_src": src,
        "others": others,
        "unknown": unknown,
        "interactions": check_interactions([drug] + others),
        "warnings": (
            disease_warnings(drug, conditions)
            if conditions else None
        ),
    }


# ============================================================
# 8. IMAGE RECOGNITION: YOLO + OCR
# ============================================================

def _box_h(b):

    ys = [p[1] for p in b]

    return max(ys) - min(ys)


def _ocr(bgr, scale=1.0, min_conf=0.2):

    res = load_ocr().readtext(
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    )

    return [
        (t, c, _box_h(b) / scale)
        for b, t, c in res
        if c >= min_conf and len(t.strip()) >= 2
    ]


def _passes(bgr):

    if max(bgr.shape[:2]) < 1500:

        yield (
            cv2.resize(
                bgr,
                None,
                fx=2,
                fy=2,
                interpolation=cv2.INTER_CUBIC
            ),
            2.0
        )

    g = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    ).apply(
        cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    )

    yield (
        cv2.cvtColor(g, cv2.COLOR_GRAY2BGR),
        1.0
    )

    yield 255 - bgr, 1.0


def read_text(bgr, min_conf=0.2):

    best_run = []
    best_im = bgr
    best_sc = -1

    for angle in (0, 90, 270):

        im = (
            bgr
            if angle == 0
            else cv2.rotate(
                bgr,
                cv2.ROTATE_90_CLOCKWISE
                if angle == 90
                else cv2.ROTATE_90_COUNTERCLOCKWISE
            )
        )

        run = _ocr(im, 1.0, min_conf)

        sc = sum(
            c * len(t)
            for t, c, _ in run
        )

        if sc > best_sc:
            best_run = run
            best_im = im
            best_sc = sc

    merged = {}

    def add(run):

        for t, c, h in run:

            k = re.sub(
                r"[^a-z0-9؀-ۿ]",
                "",
                t.lower()
            )

            if len(k) < 2:
                continue

            if k not in merged:
                merged[k] = [t, c, h]

            elif c > merged[k][1]:
                merged[k][0] = t
                merged[k][1] = c

            merged[k][2] = max(
                merged[k][2],
                h
            )

    add(best_run)

    for im, scale in _passes(best_im):

        add(
            _ocr(
                im,
                scale,
                max(min_conf, 0.35)
            )
        )

    return [
        t
        for t, _, _ in sorted(
            merged.values(),
            key=lambda x: -x[2]
        )
    ]


def detect_and_crop(img, conf=0.25):

    res = load_detector().predict(
        img,
        conf=conf,
        verbose=False
    )[0]

    if len(res.boxes) == 0:
        return img, None, 0.0

    b = res.boxes

    confs = b.conf.cpu().numpy()
    wh = b.xywh.cpu().numpy()

    i = int(
        np.argmax(
            confs * wh[:, 2] * wh[:, 3]
        )
    )

    x1, y1, x2, y2 = [
        int(v)
        for v in b.xyxy[i].cpu().numpy()
    ]

    pad = 10

    return (
        img[
            max(0, y1 - pad): y2 + pad,
            max(0, x1 - pad): x2 + pad
        ],
        (x1, y1, x2, y2),
        float(confs[i])
    )


@st.cache_data(show_spinner=False, max_entries=16)
def read_image(img_bytes: bytes, whole_photo: bool = False):

    img = cv2.imdecode(
        np.frombuffer(img_bytes, np.uint8),
        cv2.IMREAD_COLOR
    )

    if img is None:
        return None

    s = MAX_SIDE / max(img.shape[:2])

    if s < 1:

        img = cv2.resize(
            img,
            None,
            fx=s,
            fy=s,
            interpolation=cv2.INTER_AREA
        )

    if whole_photo:
        crop, box, conf = img, None, 0.0
    else:
        crop, box, conf = detect_and_crop(img)

    vis = img.copy()

    if box:

        cv2.rectangle(
            vis,
            box[:2],
            box[2:],
            (117, 158, 29),
            max(3, img.shape[1] // 200)
        )

    return {
        "ocr": read_text(crop),
        "box": box,
        "conf": conf,
        "vis": cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
    }


def scan(img_bytes):

    r = read_image(img_bytes)

    if r is None:
        return None, None

    drug = match_drug(r["ocr"])

    if drug is None and r["box"] is not None:

        r2 = read_image(
            img_bytes,
            True
        )

        d2 = (
            match_drug(r2["ocr"])
            if r2 else None
        )

        if d2:
            drug = d2
            r = {
                **r,
                "ocr": r2["ocr"]
            }

    return drug, r


# ============================================================
# 9. UI THEME: SOFT WELLNESS
# ============================================================

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&family=Poppins:wght@400;500;600;700&display=swap');

:root {
    --bg1: #E8F6F5;
    --bg2: #EEF2FF;
    --card: #FFFFFF;
    --violet: #7C6CF0;
    --violet-dark: #5B4BD6;
    --violet-soft: #ECE9FE;
    --teal: #2BB5A8;
    --teal-soft: #DDF4F1;
    --ink: #2B2A4C;
    --ink-soft: #6B6A8A;
    --line: #E3E0FB;
    --radius: 22px;
    --shadow: 0 10px 30px rgba(124, 108, 240, 0.10);
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: linear-gradient(160deg, var(--bg1) 0%, var(--bg2) 100%) !important;
    color: var(--ink) !important;
    font-family: "Cairo", "Poppins", "Segoe UI", Tahoma, sans-serif !important;
}

[data-testid="stHeader"] { background: transparent !important; }

.block-container {
    max-width: 1180px !important;
    padding-top: 1.6rem !important;
    padding-bottom: 3rem !important;
}

html { color-scheme: light !important; }
.stApp { color: var(--ink); }
.stApp li, .stApp label, .stApp small,
.stApp [data-testid="stMarkdownContainer"] p {
    color: var(--ink) !important;
    line-height: 1.8 !important;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    color: var(--ink) !important;
    font-family: "Cairo", "Poppins", sans-serif !important;
    font-weight: 700 !important;
}

[data-testid="stCaptionContainer"], .stCaption { color: var(--ink-soft) !important; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {
    background: #F6F4FF !important;
}
section[data-testid="stSidebar"] { border-right: 1px solid var(--line) !important; }
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--ink) !important; }

/* ---------- Inputs ---------- */
.stTextInput input, .stTextArea textarea {
    background: #FFFFFF !important;
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    border: 1.5px solid var(--line) !important;
    border-radius: 16px !important;
    font-size: 15px !important;
    padding: 12px 14px !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--violet) !important;
    box-shadow: 0 0 0 4px rgba(124, 108, 240, 0.15) !important;
}
input::placeholder, textarea::placeholder {
    color: #9A99B8 !important;
    -webkit-text-fill-color: #9A99B8 !important;
}

[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border: 1.5px solid var(--line) !important;
    border-radius: 16px !important;
}
[data-baseweb="select"] *, [data-baseweb="popover"] *, [data-baseweb="menu"] *, [role="listbox"] * {
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] { background: #FFFFFF !important; }
[data-baseweb="tag"] { background: var(--violet-soft) !important; border-radius: 12px !important; }
[data-baseweb="tag"] * { color: var(--violet-dark) !important; -webkit-text-fill-color: var(--violet-dark) !important; }

input[type="checkbox"], input[type="radio"] { accent-color: var(--violet) !important; }

/* ---------- Buttons ---------- */
.stApp .stButton > button, .stApp [data-testid="stFileUploader"] button {
    background: var(--violet) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: none !important;
    border-radius: 14px !important;
    font-weight: 700 !important;
    min-height: 42px;
}
.stApp .stButton > button *, .stApp [data-testid="stFileUploader"] button * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
.stApp .stButton > button:hover, .stApp [data-testid="stFileUploader"] button:hover {
    background: var(--violet-dark) !important;
}

/* ---------- Tabs as pills ---------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #FFFFFF !important;
    border: 1px solid var(--line) !important;
    border-radius: 999px !important;
    padding: 5px !important;
    gap: 4px !important;
    width: fit-content;
    box-shadow: var(--shadow);
}
[data-testid="stTabs"] button[data-baseweb="tab"] {
    border-radius: 999px !important;
    padding: 8px 22px !important;
    background: transparent !important;
    height: auto !important;
}
[data-testid="stTabs"] button[data-baseweb="tab"] * {
    color: var(--ink-soft) !important;
    -webkit-text-fill-color: var(--ink-soft) !important;
    font-weight: 700 !important;
}
[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] { background: var(--violet) !important; }
[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] { display: none !important; }

/* ---------- Containers / uploader / camera ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow);
}
[data-testid="stFileUploader"] {
    background: #FBFAFF !important;
    border: 2px dashed #C9C2FA !important;
    border-radius: 20px !important;
    padding: 10px !important;
}
[data-testid="stFileUploader"] section, [data-testid="stFileUploader"] small,
[data-testid="stFileUploaderDropzoneInstructions"] * { color: var(--ink-soft) !important; }
[data-testid="stCameraInput"] { border-radius: 20px !important; overflow: hidden; }

[data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: 1px solid var(--line) !important;
    border-radius: 18px !important;
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--ink) !important; font-weight: 700 !important; }

[data-testid="stAlert"] { border-radius: 18px !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span, [data-testid="stAlert"] li { color: var(--ink) !important; }

[data-testid="stImage"] img { border-radius: 20px !important; box-shadow: var(--shadow); }

hr { border-color: var(--line) !important; }
.stApp a { color: var(--violet-dark) !important; }

/* ---------- Material icons must keep their icon font ---------- */
[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {
    font-family: "Material Symbols Rounded", "Material Icons" !important;
    line-height: 1 !important;
}

/* ---------- File uploader (force light) ---------- */
[data-testid="stFileUploaderDropzone"] {
    background: #FBFAFF !important;
    border: 2px dashed #C9C2FA !important;
    border-radius: 18px !important;
}
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] div { color: var(--ink-soft) !important; }
[data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
}
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] * {
    background: transparent !important; color: var(--ink) !important;
}
[data-testid="stFileUploaderFile"] { background: var(--violet-soft) !important; border-radius: 14px !important; }

/* ---------- Camera ---------- */
[data-testid="stCameraInput"] { background: #FBFAFF !important; border: 2px dashed #C9C2FA !important; padding: 10px !important; }
[data-testid="stCameraInput"] > div, [data-testid="stCameraInputWebcamStyledBox"] { background: #FBFAFF !important; color: var(--ink-soft) !important; }
[data-testid="stCameraInput"] button {
    background: var(--violet) !important; border: none !important; border-radius: 14px !important;
    color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important; font-weight: 700 !important;
}
[data-testid="stCameraInput"] button * { color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important; }

/* ---------- Expander body, spinner, captions ---------- */
[data-testid="stExpander"] details, [data-testid="stExpanderDetails"] { background: #FFFFFF !important; border-radius: 18px !important; }
[data-testid="stExpander"] summary { background: #FFFFFF !important; border-radius: 18px !important; }
[data-testid="stSpinner"] *, [data-testid="stImageCaption"] { color: var(--ink-soft) !important; }

/* ---------- Tooltips (help icons) ---------- */
[data-testid="stTooltipContent"] { background: #FFFFFF !important; color: var(--ink) !important; border: 1px solid var(--line) !important; }

/* ---------- OCR chips ---------- */
.ocr-wrap { display: flex; flex-wrap: wrap; gap: 8px; padding: 4px 0; }
.ocr-chip { background: var(--violet-soft); color: var(--violet-dark); padding: 5px 14px; border-radius: 999px; font-size: 13px; font-weight: 600; direction: ltr; }
.ocr-none { color: var(--ink-soft); font-size: 14px; }

/* ---------- Custom components ---------- */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(120deg, #7C6CF0 0%, #5B4BD6 55%, #2BB5A8 130%);
    border-radius: 28px; padding: 34px 36px; margin-bottom: 18px;
    box-shadow: 0 16px 40px rgba(91, 75, 214, 0.25);
}
.hero::before, .hero::after {
    content: ""; position: absolute; border-radius: 50%;
    background: rgba(255, 255, 255, 0.10);
}
.hero::before { width: 220px; height: 220px; top: -70px; right: -50px; }
.hero::after { width: 140px; height: 140px; bottom: -60px; left: 22%; }
.hero-badge {
    display: inline-block; background: rgba(255, 255, 255, 0.20);
    color: #FFFFFF !important; padding: 5px 14px; border-radius: 999px;
    font-size: 13px; font-weight: 600; margin-bottom: 12px; position: relative;
}
.stApp .hero h1 {
    color: #FFFFFF !important; font-size: 30px !important; line-height: 1.5 !important;
    margin: 0 0 8px 0 !important; position: relative;
}
.stApp .hero p { color: #F1EEFF !important; font-size: 16px; margin: 0; position: relative; }
.hero-chips { margin-top: 18px; position: relative; display: flex; flex-wrap: wrap; gap: 8px; }
.hero-chip {
    background: rgba(255, 255, 255, 0.16); color: #FFFFFF !important;
    padding: 6px 14px; border-radius: 999px; font-size: 13px; font-weight: 600;
}

.note {
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 18px;
    padding: 14px 18px; margin-bottom: 22px; color: var(--ink-soft) !important;
    font-size: 14px; display: flex; gap: 10px; align-items: flex-start;
}
.note b { color: var(--violet-dark) !important; }

.sec-title { display: flex; align-items: center; gap: 10px; margin: 6px 0 12px 0; }
.sec-ico {
    width: 38px; height: 38px; border-radius: 14px; background: var(--violet-soft);
    display: inline-flex; align-items: center; justify-content: center; font-size: 19px;
}
.sec-title span.t { font-size: 20px; font-weight: 800; color: var(--ink); }

.result-card {
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 26px;
    padding: 24px; box-shadow: var(--shadow); margin-bottom: 14px;
}
.drug-name { font-size: 28px; font-weight: 800; color: var(--ink); line-height: 1.3; margin: 0; }
.drug-ar { font-size: 18px; color: var(--ink-soft); margin: 2px 0 12px 0; }
.pill {
    display: inline-block; padding: 5px 14px; border-radius: 999px; font-size: 13px;
    font-weight: 700; margin: 0 6px 6px 0;
}
.pill.v { background: var(--violet-soft); color: var(--violet-dark); }
.pill.t { background: var(--teal-soft); color: #176E66; }
.pill.a { background: #FFF1D6; color: #8A5A00; }

.bar-wrap { margin-top: 14px; }
.bar-head { display: flex; justify-content: space-between; font-size: 13px; font-weight: 700; color: var(--ink-soft); margin-bottom: 6px; }
.bar { height: 10px; border-radius: 999px; background: var(--violet-soft); overflow: hidden; }
.bar > div { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #7C6CF0, #2BB5A8); }

.info-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }
.info-tile { background: #FFFFFF; border: 1px solid var(--line); border-radius: 20px; padding: 14px 16px; }
.info-tile .k { font-size: 12px; font-weight: 700; color: var(--ink-soft); letter-spacing: 0.3px; }
.info-tile .v { font-size: 15px; font-weight: 700; color: var(--ink); margin-top: 3px; word-break: break-word; }

.ddi-card, .warn-card {
    background: #FFFFFF; border-radius: 20px; padding: 14px 16px; margin-bottom: 10px;
    border: 1px solid var(--line); display: flex; gap: 12px; align-items: flex-start;
}
.ddi-dot {
    flex: 0 0 40px; height: 40px; border-radius: 14px; display: flex;
    align-items: center; justify-content: center; font-size: 19px;
}
.ddi-main { flex: 1; min-width: 0; }
.ddi-pair { font-weight: 800; color: var(--ink); font-size: 15px; }
.ddi-sub { color: var(--ink-soft); font-size: 13px; }
.lvl { font-size: 12px; font-weight: 800; padding: 4px 12px; border-radius: 999px; white-space: nowrap; }
.lv-Major { background: #FDE8E8; color: #B42318; }
.lv-Moderate { background: #FFEBD6; color: #A64B00; }
.lv-Minor { background: #FFF6CC; color: #7A5F00; }
.lv-Unknown { background: #EEEDF6; color: #55546F; }
.dot-Major { background: #FDE8E8; } .dot-Moderate { background: #FFEBD6; }
.dot-Minor { background: #FFF6CC; } .dot-Unknown { background: #EEEDF6; }

.warn-card { border-left: 5px solid #F0A04B; border-radius: 20px; }
.warn-card .ev { color: var(--ink-soft); font-size: 13px; margin-top: 6px; line-height: 1.7; }

.state {
    border-radius: 18px; padding: 14px 18px; margin-bottom: 10px; font-size: 14px;
    font-weight: 600; display: flex; gap: 10px; align-items: flex-start;
}
.state.ok { background: var(--teal-soft); color: #176E66 !important; }
.state.info { background: var(--violet-soft); color: var(--violet-dark) !important; }
.state.warn { background: #FFF1D6; color: #8A5A00 !important; }
.state.bad { background: #FDE8E8; color: #B42318 !important; }

.empty {
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 26px;
    padding: 34px 24px; text-align: center; box-shadow: var(--shadow); margin-top: 18px;
}
.empty .big { font-size: 54px; }
.empty h3 { margin: 6px 0 4px 0 !important; }
.stApp .empty p { color: var(--ink-soft) !important; margin: 0 0 18px 0; }
.steps { display: flex; justify-content: center; gap: 12px; flex-wrap: wrap; }
.step { background: var(--violet-soft); color: var(--violet-dark) !important; padding: 8px 16px; border-radius: 999px; font-size: 13px; font-weight: 700; }

@media (max-width: 768px) {
    .hero { padding: 24px 20px; }
    .hero h1 { font-size: 22px !important; }
    .info-grid { grid-template-columns: 1fr; }
}
</style>
"""

RTL_CSS = """
<style>
.block-container, section[data-testid="stSidebar"] { direction: rtl !important; text-align: right !important; }
.ddi-card, .warn-card, .state, .sec-title, .note { direction: rtl; text-align: right; }
.warn-card { border-left: 1px solid var(--line); border-right: 5px solid #F0A04B; }
.bar-head { flex-direction: row-reverse; }
</style>
"""


def H(s):
    """Render an HTML snippet (indentation stripped so markdown never treats it as code)."""
    st.markdown(
        "\n".join(l.strip() for l in s.strip().splitlines() if l.strip()),
        unsafe_allow_html=True,
    )


def esc(x):
    return _html.escape(str(x))


def section_title(icon, text):
    H(f'<div class="sec-title"><span class="sec-ico">{icon}</span><span class="t">{esc(text)}</span></div>')


def state_box(kind, icon, text):
    H(f'<div class="state {kind}"><span>{icon}</span><span>{esc(text)}</span></div>')


def empty_state(lang):
    if lang == "ar":
        title, body = "جاهز لفحص دوائك", "ارفع صورة لعلبة الدواء أو استخدم الكاميرا وهنطلعلك كل المعلومات."
        steps = ["١ ارفع الصورة", "٢ نقرأ العلبة", "٣ نعرض النتيجة"]
    else:
        title, body = "Ready to check your medicine", "Upload a box photo or use the camera and we will do the rest."
        steps = ["1 Upload a photo", "2 We read the box", "3 See your results"]
    chips = "".join(f'<span class="step">{esc(s)}</span>' for s in steps)
    H(f'<div class="empty"><div class="big">💊</div><h3>{esc(title)}</h3><p>{esc(body)}</p><div class="steps">{chips}</div></div>')


def ocr_chips(lines):
    if not lines:
        H('<div class="ocr-none">-</div>')
        return
    chips = "".join(f'<span class="ocr-chip">{esc(l)}</span>' for l in lines)
    H(f'<div class="ocr-wrap">{chips}</div>')


# ============================================================
# 10. RENDER MEDICINE REPORT
# ============================================================

def render_report(rep, t, lang, det=None):

    d = rep["drug"]

    price = d.get("price_egp")
    price_text = "-" if pd.isna(price) else f"{price:g} {t['egp']}"

    group = rep["group"] if isinstance(rep["group"], str) else "-"
    if rep["group_src"] == "nn":
        group += " " + t["group_nn"]

    score = d.get("match_score", None)
    try:
        pct = max(0, min(100, float(score)))
    except (TypeError, ValueError):
        pct = None

    ar_name = d.get("commercial_name_ar")
    ar_html = f'<div class="drug-ar">{esc(ar_name)}</div>' if isinstance(ar_name, str) else ""

    route = d.get("route", "-")
    pills = f'<span class="pill t">{esc(price_text)}</span>'
    if group != "-":
        pills = f'<span class="pill v">{esc(group)}</span>' + pills
    if isinstance(route, str) and route.strip():
        pills += f'<span class="pill a">{esc(route)}</span>'

    bar = ""
    if pct is not None:
        bar = (
            f'<div class="bar-wrap"><div class="bar-head"><span>{esc(t["conf"])}</span>'
            f'<span>{pct:g}%</span></div><div class="bar"><div style="width:{pct}%"></div></div></div>'
        )

    H(
        f'<div class="result-card"><div class="drug-name">💊 {esc(d["commercial_name_en"])}</div>'
        f'{ar_html}<div>{pills}</div>{bar}</div>'
    )

    if not d.get("variant_confirmed", True):
        alts = "".join(f"<br>• {esc(a)}" for a in d.get("alternatives", []))
        H(f'<div class="state warn"><span>⚠️</span><span>{esc(t["variant_warn"])}{alts}</span></div>')

    H(
        '<div class="info-grid">'
        f'<div class="info-tile"><div class="k">{esc(t["ingredients"])}</div><div class="v">{esc(d.get("scientific_name", "-"))}</div></div>'
        f'<div class="info-tile"><div class="k">{esc(t["group"])}</div><div class="v">{esc(group)}</div></div>'
        f'<div class="info-tile"><div class="k">{esc(t["route"])}</div><div class="v">{esc(route)}</div></div>'
        f'<div class="info-tile"><div class="k">{esc(t["maker"])}</div><div class="v">{esc(d.get("manufacturer", "-"))}</div></div>'
        '</div>'
    )

    # ---- Drug interactions ----
    section_title("🧪", t["inter"])

    if rep["unknown"]:
        state_box("warn", "❓", t["unknown_meds"] + ", ".join(rep["unknown"]))

    if not rep["others"]:
        state_box("info", "💡", t["no_meds"])

    elif len(rep["interactions"]):
        for _, r in rep["interactions"].iterrows():
            lvl = r["level"] if r["level"] in LEVEL_ICON else "Unknown"
            H(
                f'<div class="ddi-card"><div class="ddi-dot dot-{lvl}">{LEVEL_ICON[lvl]}</div>'
                f'<div class="ddi-main"><div class="ddi-pair">{esc(r["drug_1"])} × {esc(r["drug_2"])}</div>'
                f'<div class="ddi-sub">{esc(r["ingredient_1"])} × {esc(r["ingredient_2"])}</div></div>'
                f'<span class="lvl lv-{lvl}">{esc(r["level"])}</span></div>'
            )
    else:
        state_box("ok", "✅", t["no_inter"])

    st.write("")

    # ---- Health warnings ----
    section_title("🩺", t["warn"])

    w = rep["warnings"]

    if w is None:
        state_box("info", "💡", t["no_conds"])

    elif len(w) == 0:
        state_box("info", "ℹ️", t["no_warn"])

    else:
        no_label = w[w["section"] == "NO LABEL"]
        hits = w[w["section"] != "NO LABEL"]

        for ing in no_label["ingredient"]:
            state_box(
                "warn", "📄",
                f"{ing}: لا توجد لصاقة openFDA لمادة واحدة أو لا يوجد اتصال بالإنترنت."
                if lang == "ar"
                else f"{ing}: No single-ingredient openFDA label found or API unavailable."
            )

        if len(hits) == 0:
            state_box("info", "ℹ️", t["no_warn"])

        for _, r in hits.iterrows():
            cond = COND_AR.get(r["condition"], r["condition"]) if lang == "ar" else r["condition"]
            H(
                f'<div class="warn-card"><div class="ddi-dot dot-Moderate">⚠️</div>'
                f'<div class="ddi-main"><div class="ddi-pair">{esc(r["ingredient"])} — {esc(cond)}</div>'
                f'<div class="ddi-sub">{esc(t["section"])}: {esc(r["section"])}</div>'
                f'<div class="ev">{esc(r["evidence"])}</div></div></div>'
            )

    if det:
        with st.expander("🔍 " + t["ocr"]):
            ocr_chips(det["ocr"])


# ============================================================
# 11. MAIN APPLICATION
# ============================================================

def main():

    st.set_page_config(
        page_title="Smart Medicine Assistant",
        page_icon="💊",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown(THEME_CSS, unsafe_allow_html=True)

    # ---------------- Language ----------------
    lang_choice = st.sidebar.radio(
        "🌐 Language / اللغة",
        ["العربية", "English"],
        horizontal=True
    )

    lang = "ar" if lang_choice == "العربية" else "en"
    t = TXT[lang]

    if lang == "ar":
        st.markdown(RTL_CSS, unsafe_allow_html=True)

    # ---------------- Required files ----------------
    missing = [f for f in REQUIRED if not (MODEL_DIR / f).exists()]

    if missing:
        st.error(t["missing"] + ", ".join(missing))
        st.stop()

    with st.spinner("Loading medicine recognition models..."):
        _bind_tables()

    # ---------------- Sidebar ----------------
    with st.sidebar:

        H(
            '<div style="text-align:center;padding:8px 0 4px 0;">'
            '<div style="font-size:42px;">🌿</div>'
            '<div style="font-weight:800;font-size:20px;color:#5B4BD6;">Medicine Assistant</div>'
            '</div>'
        )

        st.caption(
            "Drug recognition & safety platform"
            if lang == "en"
            else "منصة التعرف على الأدوية وسلامة الاستخدام"
        )

        st.divider()

        st.markdown("### 💊 " + t["meds"])

        meds_txt = st.text_area(
            t["meds"],
            help=t["meds_help"],
            height=110,
            key="meds",
            label_visibility="collapsed"
        )

        st.markdown("### 🩺 " + t["conds"])

        conditions = st.multiselect(
            t["conds"],
            list(CONDITION_KEYWORDS),
            key="conds",
            format_func=(lambda c: COND_AR.get(c, c)) if lang == "ar" else (lambda c: c),
            placeholder="اختر الحالات الصحية" if lang == "ar" else "Select health conditions",
            label_visibility="collapsed"
        )

        st.divider()

        st.caption("🔒 " + t["privacy"])
        st.caption("Data: Egyptian Drug Database · DDInter · openFDA · YOLOv8")

    current_meds = [m.strip() for m in meds_txt.splitlines() if m.strip()]

    # ---------------- Hero header ----------------
    chips = (
        ["📷 YOLOv8", "🔤 OCR", "🧪 DDInter", "📄 openFDA"]
    )
    chips_html = "".join(f'<span class="hero-chip">{c}</span>' for c in chips)
    badge = "رعاية صحية ذكية" if lang == "ar" else "Smart health care"

    H(
        f'<div class="hero"><span class="hero-badge">🌿 {esc(badge)}</span>'
        f'<h1>{esc(t["title"])}</h1><p>{esc(t["sub"])}</p>'
        f'<div class="hero-chips">{chips_html}</div></div>'
    )

    H(f'<div class="note"><span>🛡️</span><span>{esc(t["disclaimer"])}</span></div>')

    # ---------------- Tabs ----------------
    tab_scan, tab_manual = st.tabs([
        "📷 " + t["tab_scan"],
        "🔎 " + t["tab_manual"]
    ])

    # ---------------- Scan tab ----------------
    with tab_scan:

        section_title("📸", "افحص علبة الدواء" if lang == "ar" else "Scan medicine package")

        st.caption(
            "ارفع صورة واضحة لواجهة العلبة أو استخدم الكاميرا."
            if lang == "ar"
            else "Upload a clear front-facing medicine package photo or use your camera."
        )

        upload_col, camera_col = st.columns(2)

        with upload_col:
            with st.container(border=True):
                st.markdown("#### 📁 " + t["upload"])
                up = st.file_uploader(
                    t["upload"],
                    type=["jpg", "jpeg", "png", "webp"],
                    key="upload",
                    label_visibility="collapsed"
                )

        with camera_col:
            with st.container(border=True):
                st.markdown("#### 📷 " + t["camera"])
                cam = st.camera_input(
                    t["camera"],
                    key="cam",
                    label_visibility="collapsed"
                )

        src = up if up is not None else cam

        if src is None:

            empty_state(lang)

        else:

            with st.spinner(t["reading"]):
                drug, det = scan(src.getvalue())

            st.write("")

            if det is None:

                state_box("bad", "❌", t["not_rec"])

            elif drug is None:

                state_box("bad", "🔍", t["not_rec"])

                with st.expander("🔍 " + t["ocr"]):
                    ocr_chips(det["ocr"])

            else:

                section_title("✨", "نتيجة التعرف على الدواء" if lang == "ar" else "Recognition result")

                image_col, result_col = st.columns([1, 2])

                with image_col:
                    st.image(
                        det["vis"],
                        caption=(
                            "الصورة بعد تحديد العلبة"
                            if lang == "ar"
                            else "Detected medicine package"
                        ),
                        use_container_width=True
                    )

                with result_col:
                    render_report(
                        build_report(drug, current_meds, conditions),
                        t,
                        lang,
                        det
                    )

    # ---------------- Manual search tab ----------------
    with tab_manual:

        section_title("🔎", "ابحث عن دواء بالاسم" if lang == "ar" else "Search medicine by name")

        st.caption(
            "اكتب اسم الدواء للبحث في قاعدة البيانات."
            if lang == "ar"
            else "Enter a medicine name to search the database."
        )

        with st.container(border=True):

            name = st.text_input(
                t["manual"],
                key="manual_name",
                placeholder="مثال: ACTOS" if lang == "ar" else "Example: ACTOS"
            )

        if name.strip():

            drug = find_drug(name.strip())

            st.write("")

            if drug is None:

                state_box("warn", "🔍", t["not_found"])

            else:

                render_report(
                    build_report(drug, current_meds, conditions),
                    t,
                    lang
                )

        else:

            empty_state(lang)


# ============================================================
# 12. RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    main()