"""Synthetic healthcare corpus with ground truth.

For every fictional clinic: a policies PDF, a pharmacy/telehealth HTML page, a billing FAQ CSV, a visitor PDF
and a staff Markdown note. Facts (fees, hours, day counts) are randomised per clinic, so documents are
near-duplicates that differ only in numbers and clinic name - retrieval must really discriminate.

Outputs (default data/synthetic):
  docs/       the files to ingest
  truth/      exact text each document was generated from  -> extraction WER
  qa.jsonl    {question, reference, key_fact, doc_id, audience} -> retrieval + answer evaluation
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np
import yaml
from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CLINICS = ["Riverside", "Maple Grove", "Harborview", "Cedar Park", "Lakeshore", "Stonebridge", "Willow Creek",
           "Summit Ridge", "Oakdale", "Briarwood", "Fairmont", "Eastgate", "Pinehurst", "Meadowbrook", "Redwood",
           "Sunnydale", "Ironwood", "Bayfront", "Glenview", "Northfield"]


def facts(rng):
    o = rng.choice([7, 8, 9]); c = rng.choice([17, 18, 19, 20])
    return dict(noshow=rng.choice(range(25, 100, 5)), cancel_h=rng.choice([12, 24, 48]), refund_d=rng.choice(range(14, 65, 2)),
                tele_min=rng.choice([5, 10, 15, 20, 30]), rx_open=o, rx_close=c - 12, records_fee=f"{rng.choice([10, 15, 25, 40, 50, 75]) / 100:.2f}",
                auth_lo=rng.choice([2, 3, 4, 5]), parking_h=rng.choice([1, 2, 3]), plan_m=rng.choice([6, 9, 12, 18, 24]),
                aid_pct=rng.choice(range(200, 410, 25)), appeal_d=rng.choice([60, 90, 120, 180]), reset_min=rng.choice([10, 15, 30, 60]),
                bp_sys=rng.choice([170, 180, 190]), bp_dia=rng.choice([110, 120]), phone=f"555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}")


LEVELS = {"clean": dict(blur=0, noise=0, rot=0, size=26), "light": dict(blur=0.7, noise=14, rot=0.6, size=24),
          "heavy": dict(blur=1.3, noise=38, rot=1.6, size=20)}


def scan_pdf(path: Path, blocks: list[tuple[str, str]], level: str, rng):
    """Image-only PDF (no text layer) with scanner-like degradation, for OCR/WER evaluation."""
    L = LEVELS[level]
    reg, bold = ImageFont.truetype("DejaVuSans.ttf", L["size"]), ImageFont.truetype("DejaVuSans-Bold.ttf", L["size"] + 3)
    im = Image.new("L", (1240, 1000), 255); d = ImageDraw.Draw(im); y = 60
    for head, body in blocks:
        d.text((70, y), head, fill=20, font=bold); y += L["size"] + 26
        line = ""
        for w in body.split():
            if d.textlength(line + " " + w, font=reg) > 1080:
                d.text((70, y), line.strip(), fill=20, font=reg); y += L["size"] + 12; line = ""
            line += " " + w
        d.text((70, y), line.strip(), fill=20, font=reg); y += L["size"] + 34
    if L["rot"]:
        im = im.rotate(rng.uniform(-L["rot"], L["rot"]), fillcolor=255, resample=Image.BICUBIC)
    if L["blur"]:
        im = im.filter(ImageFilter.GaussianBlur(L["blur"]))
    if L["noise"]:
        a = np.array(im, dtype="float32") + np.random.default_rng(rng.randint(0, 10**6)).normal(0, L["noise"], (im.height, im.width))
        im = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    im.convert("RGB").save(path, "PDF", resolution=150)


def slug(s): return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def make(out: Path, n_clinics: int, seed: int, scans: int = 0):
    rng = random.Random(seed)
    for d in ("docs", "truth"):
        (out / d).mkdir(parents=True, exist_ok=True)
    qa = []

    def truth(name, text): (out / "truth" / f"{name}.txt").write_text(text, encoding="utf-8")
    def meta(name, **m): (out / "docs" / f"{name}.meta.yaml").write_text(yaml.dump(m))

    for cname in CLINICS[:n_clinics]:
        f, sl, C = facts(rng), slug(cname), f"{cname} Clinic"
        aud = "patient"

        def add_qa(doc, q, ref, key, audience=aud): qa.append(dict(question=q, reference=ref, key_fact=key, doc_id=doc, audience=audience))

        # ---------- PDF: policies (heading + paragraphs)
        did = f"{sl}-policies"
        secs = [
            ("1. Appointments and cancellations",
             rng.choice([f"At {C}, please cancel at least {f['cancel_h']} hours before your visit. A missed appointment or late cancellation carries a no-show fee of ${f['noshow']}.",
                         f"{C} asks patients to give {f['cancel_h']} hours notice to cancel. If you miss your appointment without notice the no-show fee is ${f['noshow']}."])),
            ("2. Refunds and billing",
             rng.choice([f"{C} refunds overpayments within {f['refund_d']} business days to the original payment method. Balances can be spread over {f['plan_m']} monthly instalments.",
                         f"Overpayments at {C} are returned within {f['refund_d']} business days. You may split a balance into {f['plan_m']} monthly payments."])),
            ("3. Medical records",
             f"A paper copy of your medical records at {C} costs ${f['records_fee']} per page. Electronic copies are free and ready in 5 business days."),
        ]
        pdf = FPDF(); pdf.add_page(); pdf.set_title(f"{C} Patient Policies")
        for h, body in secs:
            pdf.set_font("Helvetica", "B", 13); pdf.multi_cell(0, 8, h, new_x="LMARGIN", new_y="NEXT"); pdf.set_font("Helvetica", "", 11); pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT"); pdf.ln(3)
        pdf.output(str(out / "docs" / f"{did}.pdf"))
        truth(f"{did}.pdf", "\n".join(f"{h}\n{b}" for h, b in secs))
        meta(f"{did}.pdf", doc_id=did, title=f"{C} Patient Policies", doc_type="policy", audience=aud, version="1.0")
        add_qa(did, f"What is the no-show fee at {C}?", f"The no-show fee at {C} is ${f['noshow']}.", f"${f['noshow']}")
        add_qa(did, f"How many hours notice must I give to cancel at {C}?", f"Cancel at least {f['cancel_h']} hours before your visit.", f"{f['cancel_h']} hours")
        add_qa(did, f"How long does {C} take to refund an overpayment?", f"{C} refunds overpayments within {f['refund_d']} business days.", f"{f['refund_d']} business days")
        add_qa(did, f"What does a paper copy of my records cost at {C}?", f"A paper copy of your records at {C} costs ${f['records_fee']} per page.", f"${f['records_fee']}")

        # ---------- scanned variants of the policies (OCR/WER test set; kept out of docs/ so the KB stays clean)
        if cname in CLINICS[:scans]:
            for lv in LEVELS:
                nm = f"{sl}-policies-scan-{lv}"
                (out / "scans").mkdir(exist_ok=True)
                scan_pdf(out / "scans" / f"{nm}.pdf", secs, lv, random.Random(f"{seed}-{nm}"))   # own RNG: never perturbs the facts
                truth(f"{nm}.pdf", "\n".join(f"{h}\n{b}" for h, b in secs))
                (out / "scans" / f"{nm}.pdf.meta.yaml").write_text(yaml.dump(dict(doc_id=nm, title=f"{C} Policies (scan, {lv})", doc_type="policy", audience=aud)))

        # ---------- HTML: pharmacy + telehealth
        did = f"{sl}-pharmacy"
        hs = [("Pharmacy hours", f"The {C} pharmacy is open from {f['rx_open']} AM to {f['rx_close']} PM every weekday."),
              ("Telehealth visits", f"For a telehealth visit at {C}, the video link is sent {f['tele_min']} minutes before your appointment.")]
        li = [f"Visitor parking at {C} is free for the first {f['parking_h']} hours."]
        html = f"<html><head><title>{C} Pharmacy and Telehealth</title></head><body><nav>menu</nav><h1>{C} Pharmacy and Telehealth</h1>"
        html += "".join(f"<h2>{h}</h2><p>{b}</p>" for h, b in hs) + "<h2>Parking</h2><ul>" + "".join(f"<li>{x}</li>" for x in li) + "</ul></body></html>"
        (out / "docs" / f"{did}.html").write_text(html)
        truth(f"{did}.html", f"{C} Pharmacy and Telehealth\n" + "\n".join(f"{h}\n{b}" for h, b in hs) + "\nParking\n" + "\n".join(li))
        meta(f"{did}.html", doc_id=did, title=f"{C} Pharmacy and Telehealth", doc_type="guideline", audience=aud, version="1.0")
        add_qa(did, f"What time does the {C} pharmacy open?", f"The {C} pharmacy opens at {f['rx_open']} AM.", f"{f['rx_open']} AM")
        add_qa(did, f"When is the telehealth link sent at {C}?", f"The telehealth link at {C} is sent {f['tele_min']} minutes before the appointment.", f"{f['tele_min']} minutes")

        # ---------- CSV FAQ
        did = f"{sl}-billing-faq"
        rows = [(f"How long does prior authorization take at {C}?", f"Prior authorization at {C} takes {f['auth_lo']} to {f['auth_lo'] + 3} business days."),
                (f"How long do I have to appeal a denied claim at {C}?", f"Appeals must be filed within {f['appeal_d']} days."),
                (f"Who qualifies for financial assistance at {C}?", f"Households below {f['aid_pct']}% of the federal poverty level may qualify."),
                (f"How long is the portal password reset link valid at {C}?", f"The reset link expires after {f['reset_min']} minutes.")]
        with open(out / "docs" / f"{did}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["question", "answer"]); w.writerows(rows)
        truth(f"{did}.csv", "\n".join(f"{q}\n{a}" for q, a in rows))
        meta(f"{did}.csv", doc_id=did, title=f"{C} Billing FAQ", doc_type="faq", audience=aud, version="1.0")
        keys = [f"{f['auth_lo']} to {f['auth_lo'] + 3} business days", f"{f['appeal_d']} days", f"{f['aid_pct']}%", f"{f['reset_min']} minutes"]
        for (q, a), k in zip(rows, keys):
            add_qa(did, q, a, k)

        # ---------- PDF: visitor info (short)
        did = f"{sl}-visitors"
        vt = [("1. Contact", f"Call the {C} front desk on {f['phone']} for directions and accessibility help."),
              ("2. Parking", f"Parking at {C} is free for the first {f['parking_h']} hours, then billed hourly.")]
        pdf = FPDF(); pdf.add_page(); pdf.set_title(f"{C} Visitor Information")
        for h, body in vt:
            pdf.set_font("Helvetica", "B", 13); pdf.multi_cell(0, 8, h, new_x="LMARGIN", new_y="NEXT"); pdf.set_font("Helvetica", "", 11); pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT"); pdf.ln(3)
        pdf.output(str(out / "docs" / f"{did}.pdf"))
        truth(f"{did}.pdf", "\n".join(f"{h}\n{b}" for h, b in vt))
        meta(f"{did}.pdf", doc_id=did, title=f"{C} Visitor Information", doc_type="guideline", audience=aud, version="1.0")
        add_qa(did, f"What is the front desk phone number at {C}?", f"The front desk phone number at {C} is {f['phone']}.", f['phone'])

        # ---------- Markdown: staff note
        did = f"{sl}-staff"
        body = (f"# {C} escalation notes\n\n## Blood pressure calls\n"
                f"At {C}, transfer a caller to the nurse when a home blood pressure reading is {f['bp_sys']}/{f['bp_dia']} mmHg or higher with symptoms.\n")
        (out / "docs" / f"{did}.md").write_text(f"---\ndoc_id: {did}\ntitle: {C} Staff Escalation Notes\ndoc_type: guideline\naudience: staff\nversion: '1.0'\n---\n{body}")
        truth(f"{did}.md", f"{C} escalation notes\nBlood pressure calls\n" + body.split("calls\n", 1)[1])
        add_qa(did, f"At {C}, what blood pressure reading means a caller goes to the nurse?", f"At {C}, transfer the caller to the nurse at {f['bp_sys']}/{f['bp_dia']} mmHg or higher with symptoms.",
               f"{f['bp_sys']}/{f['bp_dia']}", audience="staff")

    with open(out / "qa.jsonl", "w") as fh:
        for r in qa:
            fh.write(json.dumps(r) + "\n")
    print(f"{n_clinics} clinics -> {len(list((out / 'docs').glob('*')) ) - 0} files, {len(qa)} QA pairs in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic"); ap.add_argument("--clinics", type=int, default=12); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--scans", type=int, default=6, help="clinics that also get scanned PDFs x3 noise levels")
    a = ap.parse_args()
    make(Path(a.out), min(a.clinics, len(CLINICS)), a.seed, a.scans)
