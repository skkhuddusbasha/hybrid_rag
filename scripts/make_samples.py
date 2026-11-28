"""Generates the multi-format fictional sample files (html, pdf, csv, png) in data/raw."""
from pathlib import Path

import yaml
from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFont

OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

# ---------------- HTML (table -> key:value rows)
(OUT / "visitor_guide.html").write_text("""<html><head><title>Clinic Visitor Guide</title>
<meta name="rag:doc_id" content="visitor-guide"><meta name="rag:doc_type" content="guideline">
<meta name="rag:audience" content="patient"><meta name="rag:version" content="1.1">
<style>body{color:red}</style></head><body><nav>Home | About</nav>
<h1>Clinic Visitor Guide</h1>
<h2>Visiting hours</h2>
<p>Visitors are welcome in outpatient areas from 8 AM to 8 PM. Up to two visitors may accompany a patient at one time.</p>
<h2>Department contacts</h2>
<table><tr><th>Department</th><th>Hours</th><th>Phone</th></tr>
<tr><td>Billing office</td><td>9 AM to 5 PM weekdays</td><td>555-010-2200</td></tr>
<tr><td>Pharmacy</td><td>8 AM to 6 PM</td><td>555-010-2300</td></tr>
<tr><td>Medical records</td><td>10 AM to 4 PM weekdays</td><td>555-010-2400</td></tr></table>
<h2>Parking</h2><ul><li>Visitor parking is free for the first 2 hours.</li><li>After that the rate is $4 per hour.</li><li>Valet is available at the main entrance.</li></ul>
<footer>(c) Clinic</footer><script>alert(1)</script></body></html>""")

# ---------------- CSV FAQ
(OUT / "portal_faq.csv").write_text(
"""question,answer
How do I reset my patient portal password?,Select Forgot Password on the portal login page. A reset link is sent to your registered email and expires after 30 minutes.
Can I request my medical records through the portal?,Yes. Open Records and choose Request Copy. Electronic copies are ready within 5 business days. Paper copies carry a fee of $0.25 per page.
How do I add a family member to my portal?,Proxy access requires a signed authorization form. Bring a photo ID to the front desk to complete it.
""")
(OUT / "portal_faq.csv.meta.yaml").write_text(yaml.dump({
    "doc_id": "portal-faq", "title": "Patient Portal FAQ", "doc_type": "faq", "audience": "patient", "version": "1.0"}))

# ---------------- PDF: long sections that drift across topics (shows semantic cuts)
pdf = FPDF(); pdf.set_auto_page_break(True, 15); pdf.add_page()
pdf.set_title("Patient Handbook")
def H(t): pdf.set_font("Helvetica", "B", 13); pdf.multi_cell(0, 8, t); pdf.ln(1)
def P(t): pdf.set_font("Helvetica", "", 11); pdf.multi_cell(0, 6, t); pdf.ln(3)
H("1. WELCOME AND PRIVACY")
P("Welcome to our clinic. We are committed to treating every patient with dignity and respect. Your care team includes physicians, nurses and support staff who coordinate your treatment. "
  "We protect your protected health information under federal privacy law. You may ask for a copy of your medical records at any time, and we will respond within 30 days. "
  "You can also ask us to correct information in your record that you believe is wrong. We never share your information for marketing without written permission. "
  "On a different note, our building is fully wheelchair accessible and interpreters are available at no cost in more than 20 languages. Please tell the front desk if you need one. "
  "Parking is available in the north lot, and the lot closes at 9 PM.")
H("2. MANAGING YOUR MEDICATIONS")
P("Keep an up to date list of every medicine you take, including over the counter products and supplements. Bring the list to each visit. "
  "For example, metformin 500 mg is commonly taken twice daily with meals for diabetes, while lisinopril 10 mg is usually taken once daily for hypertension. Never change a dose without speaking to your prescriber. "
  "Store medicines in a cool dry place away from children. Dispose of unused opioid tablets at a pharmacy take-back kiosk. "
  "Separately, flu vaccines are offered every autumn at no charge to patients covered by Medicare or Medicaid, and the clinic holds walk-in vaccine days each October.")
pdf.output(str(OUT / "patient_handbook.pdf"))
(OUT / "patient_handbook.pdf.meta.yaml").write_text(yaml.dump({
    "doc_id": "patient-handbook", "title": "Patient Handbook", "doc_type": "guideline", "audience": "patient", "version": "4.0"}))

# ---------------- PNG figure: blood pressure chart
W, Hh = 900, 520
im = Image.new("RGB", (W, Hh), "white"); d = ImageDraw.Draw(im)
try:
    f = ImageFont.truetype("DejaVuSans-Bold.ttf", 26); f2 = ImageFont.truetype("DejaVuSans.ttf", 20)
except OSError:
    f = f2 = ImageFont.load_default()
d.text((30, 20), "Blood Pressure Categories (mmHg)", fill="black", font=f)
rows = [("Normal", "below 120 / 80", "#4caf50"), ("Elevated", "120-129 / below 80", "#cddc39"),
        ("Stage 1 hypertension", "130-139 / 80-89", "#ffc107"), ("Stage 2 hypertension", "140+ / 90+", "#ff7043"),
        ("Hypertensive crisis", "above 180 / 120 - call 911", "#d32f2f")]
for i, (n, v, col) in enumerate(rows):
    y = 80 + i * 80
    d.rectangle([30, y, 40 + (i + 1) * 140, y + 60], fill=col)
    d.text((45, y + 16), f"{n}:  {v}", fill="black", font=f2)
im.save(OUT / "blood_pressure_chart.png")
(OUT / "blood_pressure_chart.png.meta.yaml").write_text(yaml.dump({
    "doc_id": "bp-chart", "title": "Blood pressure categories chart", "doc_type": "figure", "audience": "patient", "version": "1.0",
    "caption": "Colour-coded chart of blood pressure categories from normal to hypertensive crisis.",
    "alt_text": "Horizontal bars labelled Normal, Elevated, Stage 1 hypertension, Stage 2 hypertension and Hypertensive crisis with mmHg ranges."}))
print("samples written:", sorted(p.name for p in OUT.iterdir()))
