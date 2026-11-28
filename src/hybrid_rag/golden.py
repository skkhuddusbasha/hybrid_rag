"""Golden set: build -> validate -> group-split.

Base facts come from the synthetic QA (every answer has a ground-truth key fact in a known document).
Each base question is expanded into harder variants so retrieval has something to get wrong:

  exact          original wording incl. clinic name
  paraphrase     lexical gap ("no-show fee" -> "charged if I skip an appointment")
  typo           character swaps/drops in ordinary words
  clinic_typo    typo inside the clinic name (near-duplicate documents make this the hardest case)
  abbrev         clinical shorthand (BP, Rx, PA)
  oos            out-of-scope: must be refused, several name a real clinic to tempt the retriever

Variants of one base question share a `group`; dev/test are split BY GROUP so the same fact never sits on
both sides (leakage would make tuned numbers look better than they are).
"""
import hashlib
import json
import random
import re
from pathlib import Path

KINDS = [("noshow", r"no-show fee"), ("cancel", r"hours notice"), ("refund", r"refund an overpayment"),
         ("records", r"paper copy of my records"), ("pharmacy", r"pharmacy open"), ("telehealth", r"telehealth link"),
         ("priorauth", r"prior authorization"), ("appeal", r"appeal a denied claim"), ("aid", r"financial assistance"),
         ("reset", r"password reset"), ("phone", r"front desk phone"), ("bp", r"blood pressure reading")]

PARAPHRASE = {
    "noshow": ["How much do I get charged if I skip an appointment at {C}?", "What penalty applies when a patient misses a visit at {C}?"],
    "cancel": ["How far ahead do I need to cancel an appointment at {C}?", "What is the minimum notice for cancelling at {C}?"],
    "refund": ["How soon will I get my money back after overpaying at {C}?", "When does {C} return extra money I paid?"],
    "records": ["What is the price per page for printed medical records from {C}?", "How much does {C} charge for hard copies of my health records?"],
    "pharmacy": ["When does the pharmacy at {C} start serving customers?", "What are the opening hours of the {C} drugstore?"],
    "telehealth": ["How early do I receive the video visit link at {C}?", "How many minutes before my virtual appointment at {C} does the link arrive?"],
    "priorauth": ["How many days does {C} need to get insurer approval for imaging?", "What is the wait for pre-authorization at {C}?"],
    "appeal": ["What is the deadline to dispute a rejected claim at {C}?", "How long do patients have to contest a denial at {C}?"],
    "aid": ["Which households get a discount on bills at {C}?", "What income level qualifies for charity care at {C}?"],
    "reset": ["How long is the link valid when I forget my portal password at {C}?", "When does the password recovery email expire at {C}?"],
    "phone": ["What number do I call to reach reception at {C}?", "How can I phone the front desk of {C}?"],
    "bp": ["At {C}, when must staff pass a hypertensive caller to a nurse?", "At {C}, how high can a home reading be before the nurse takes the call?"],
}
ABBREV = {"bp": "At {C}, what BP reading sends a caller to the nurse?", "pharmacy": "What time is the Rx counter open at {C}?",
          "priorauth": "How long is the PA wait at {C}?"}
OOS = ["Does {C} offer dental implants?", "What is the CEO's salary at {C}?", "What is the best pizza near {C}?", "Who won the football world cup?",
       "What will the weather be tomorrow?", "How do I fix my car engine?", "Can you recommend a good lawyer?", "What is the parking ticket fine downtown?",
       "Does {C} sell cosmetic products?", "How tall is Mount Everest?", "What bus goes to {C} from the airport?", "Translate hello into French.",
       "Does {C} have a gym membership?", "What is the capital of Australia?", "Is {C} hiring software engineers?", "How do I bake sourdough bread?",
       "What movies are showing tonight?", "What is the stock price of {C}?", "Which tennis racket is best for beginners?", "Does {C} accept bitcoin for veterinary care?"]
_CLINIC = re.compile(r"([A-Z][A-Za-z]+(?: [A-Z][a-z]+)?) Clinic")


def kind_of(q: str):
    return next((k for k, rx in KINDS if re.search(rx, q)), None)


def typo(text: str, rng: random.Random, n=2, protect: set[str] = frozenset()) -> str:
    words = text.split()
    cand = [i for i, w in enumerate(words) if len(w) > 4 and w.strip("?.,$").lower() not in protect and w[0].islower()]
    for i in rng.sample(cand, min(n, len(cand))):
        w, j = words[i], rng.randrange(1, len(words[i]) - 2)
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:] if rng.random() < .6 else w[:j] + w[j + 1:]
    return " ".join(words)


def build(qa_path: Path, seed=11, n_exact=60, n_para=80, n_typo=50, n_ctypo=30) -> list[dict]:
    rng = random.Random(seed)
    base = [json.loads(l) for l in qa_path.read_text().splitlines()]
    for i, b in enumerate(base):
        b["kind"], b["group"] = kind_of(b["question"]), f"g{i:03d}"
        m = _CLINIC.search(b["question"]); b["clinic"] = m.group(1).removeprefix("At ") + " Clinic" if m else None
    out = []

    def add(b, cat, q):
        out.append(dict(id=f"{b['group']}-{cat}", group=b["group"], category=cat, question=q, audience=b["audience"], answerable=True,
                        gold_doc=b["doc_id"], key_fact=b["key_fact"], kind=b["kind"], clinic=b["clinic"]))

    pick = lambda n, pool=base: rng.sample(pool, min(n, len(pool)))
    for b in pick(n_exact): add(b, "exact", b["question"])
    for b in pick(n_para, [x for x in base if x["kind"] in PARAPHRASE]):
        add(b, "paraphrase", rng.choice(PARAPHRASE[b["kind"]]).format(C=b["clinic"]))
    for b in pick(n_typo): add(b, "typo", typo(b["question"], rng, 2, set(b["clinic"].lower().split()) if b["clinic"] else set()))
    for b in pick(n_ctypo, [x for x in base if x["clinic"]]):
        c = b["clinic"].split()[0]
        bad = next((c[:j] + c[j + 1] + c[j] + c[j + 2:] for j in range(2, len(c) - 1) if c[j] != c[j + 1]), c[:-1])   # guaranteed to differ
        add(b, "clinic_typo", b["question"].replace(c, bad, 1))
    for b in [x for x in base if x["kind"] in ABBREV]:
        if rng.random() < .6: add(b, "abbrev", ABBREV[b["kind"]].format(C=b["clinic"]))
    clinics = sorted({b["clinic"] for b in base if b["clinic"]})
    for i, t in enumerate(OOS):
        out.append(dict(id=f"oos{i:02d}", group=f"oos{i:02d}", category="oos", question=t.format(C=clinics[i % len(clinics)]), audience="patient",
                        answerable=False, gold_doc=None, key_fact=None, kind=None, clinic=None))
    return out


def split(items: list[dict], dev_frac=0.6, seed=11) -> list[dict]:
    """Deterministic split BY GROUP so variants of one fact never straddle dev/test."""
    groups = sorted({i["group"] for i in items})
    order = sorted(groups, key=lambda g: hashlib.sha1(f"{seed}{g}".encode()).hexdigest())
    dev = set(order[:round(len(order) * dev_frac)])
    for i in items:
        i["split"] = "dev" if i["group"] in dev else "test"
    return items


def validate(items: list[dict], chunks: list[dict]) -> dict:
    """Check labels against the actual index. `chunks` = payloads of every indexed text chunk.
    Fills item['gold_chunk_ids'] (chunks of the gold doc containing the key fact)."""
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    issues, seen_q = [], {}
    for it in items:
        if it["question"].lower() in seen_q:
            issues.append({"id": it["id"], "type": "DUPLICATE_QUESTION", "detail": f"same as {seen_q[it['question'].lower()]}"})
        seen_q[it["question"].lower()] = it["id"]
        it["gold_chunk_ids"] = []
        if not it["answerable"]:
            continue
        docs = by_doc.get(it["gold_doc"], [])
        if not docs:
            issues.append({"id": it["id"], "type": "GOLD_DOC_NOT_INDEXED", "detail": it["gold_doc"]}); continue
        fact = it["key_fact"].lower()
        it["gold_chunk_ids"] = [c["_id"] for c in docs if fact in c["text"].lower()]
        if not it["gold_chunk_ids"]:
            where = "split across chunks" if fact in " ".join(c["text"] for c in docs).lower() else "absent from document"
            issues.append({"id": it["id"], "type": "KEY_FACT_NOT_IN_ANY_CHUNK", "detail": f"{it['key_fact']!r} {where}"})
        elsewhere = sum(1 for d, cs in by_doc.items() if d != it["gold_doc"] and any(fact in c["text"].lower() for c in cs))
        it["facts_elsewhere"] = elsewhere
    cats, splits = {}, {}
    for it in items:
        cats.setdefault(it["category"], {"dev": 0, "test": 0})[it["split"]] += 1
        splits[it["split"]] = splits.get(it["split"], 0) + 1
    dev_g = {i["group"] for i in items if i["split"] == "dev"}
    leak = sorted(dev_g & {i["group"] for i in items if i["split"] == "test"})
    amb = [i["id"] for i in items if i.get("facts_elsewhere", 0) > 0]
    return {"n": len(items), "answerable": sum(i["answerable"] for i in items), "oos": sum(not i["answerable"] for i in items),
            "categories": cats, "splits": splits, "issues": issues, "group_leakage": leak,
            "ambiguous_fact_strings": {"items": len(amb), "note": "key fact string also occurs in another document; relevance requires the gold doc id so this is safe, but shows distractor risk"},
            "ok": not issues and not leak}


def save(items: list[dict], path: Path):
    path.write_text("\n".join(json.dumps(i) for i in items) + "\n")


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()]
