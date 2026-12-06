"""Generate synthetic Ontario patients and save them in SQLite (data/hospital.db).

All data is FAKE (made with the Faker library). No real patient is used.
Run:  python data/generate_patients.py
"""
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

DB_PATH = Path(__file__).parent / "hospital.db"
N_PATIENTS = 150
SEED = 248  # fixed seed so every teammate gets the same data

fake = Faker("en_CA")
Faker.seed(SEED)
random.seed(SEED)
TODAY = date(2026, 11, 20)

# Coverage mix (roughly what a Toronto reception desk could see)
COVERAGE_TYPES = [
    ("OHIP", 0.70),            # Ontario Health Insurance Plan
    ("UHIP", 0.07),            # University Health Insurance Plan (international students)
    ("IFHP", 0.05),            # Interim Federal Health Program (refugee claimants)
    ("PRIVATE_TRAVEL", 0.06),  # visitor with private travel insurance
    ("UNINSURED", 0.12),       # no coverage
]
DEPARTMENTS = ["Emergency", "Family Medicine", "Cardiology", "Orthopedics",
               "Pediatrics", "Diagnostic Imaging", "Obstetrics"]
REASONS = ["chest pain", "fracture follow-up", "fever", "annual check-up",
           "x-ray", "prenatal visit", "abdominal pain", "asthma"]
INSURERS = {"UHIP": "Sun Life (UHIP)", "PRIVATE_TRAVEL": "Manulife Travel",
            "IFHP": "Government of Canada (IFHP)"}

SCHEMA = """
DROP TABLE IF EXISTS patient;
DROP TABLE IF EXISTS coverage;
DROP TABLE IF EXISTS encounter;
CREATE TABLE patient (
    patient_id   TEXT PRIMARY KEY,
    first_name   TEXT, last_name TEXT, birth_date TEXT, sex TEXT,
    phone        TEXT, address TEXT, city TEXT, postal_code TEXT,
    language     TEXT
);
CREATE TABLE coverage (
    patient_id   TEXT REFERENCES patient(patient_id),
    coverage_type TEXT,          -- OHIP / UHIP / IFHP / PRIVATE_TRAVEL / UNINSURED
    health_card_number TEXT,     -- only for OHIP (fake 10 digits + version code)
    card_expiry  TEXT,
    insurer      TEXT,
    resident_since TEXT
);
CREATE TABLE encounter (
    encounter_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id   TEXT REFERENCES patient(patient_id),
    visit_date   TEXT, department TEXT, reason TEXT
);
"""


def pick_coverage():
    r, acc = random.random(), 0.0
    for name, p in COVERAGE_TYPES:
        acc += p
        if r <= acc:
            return name
    return "UNINSURED"


def main():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    for i in range(N_PATIENTS):
        pid = f"P-{1001 + i}"
        sex = random.choice(["F", "M"])
        first = fake.first_name_female() if sex == "F" else fake.first_name_male()
        birth = fake.date_of_birth(minimum_age=0, maximum_age=95)
        conn.execute(
            "INSERT INTO patient VALUES (?,?,?,?,?,?,?,?,?,?)",
            (pid, first, fake.last_name(), birth.isoformat(), sex,
             fake.phone_number(), fake.street_address(), "Toronto",
             fake.postalcode_in_province("ON"),
             random.choice(["English"] * 6 + ["French", "Farsi", "Mandarin", "Spanish"])),
        )
        ctype = pick_coverage()
        card, expiry, insurer = None, None, INSURERS.get(ctype)
        if ctype == "OHIP":
            card = f"{random.randint(10**9, 10**10 - 1)}-{random.choice('ABCDEFGHJK')}{random.choice('ABCDEFGHJK')}"
            # about 1 in 4 OHIP cards is expired
            delta = random.randint(-400, -1) if random.random() < 0.25 else random.randint(30, 1800)
            expiry = (TODAY + timedelta(days=delta)).isoformat()
        elif ctype in ("UHIP", "PRIVATE_TRAVEL", "IFHP"):
            expiry = (TODAY + timedelta(days=random.randint(-60, 365))).isoformat()
        resident_since = fake.date_between(start_date="-30y", end_date="-1m").isoformat()
        conn.execute("INSERT INTO coverage VALUES (?,?,?,?,?,?)",
                     (pid, ctype, card, expiry, insurer, resident_since))
        for _ in range(random.randint(1, 4)):
            conn.execute(
                "INSERT INTO encounter (patient_id, visit_date, department, reason) VALUES (?,?,?,?)",
                (pid, fake.date_between(start_date="-3y", end_date=TODAY).isoformat(),
                 random.choice(DEPARTMENTS), random.choice(REASONS)),
            )
    conn.commit()
    counts = conn.execute("SELECT coverage_type, COUNT(*) FROM coverage GROUP BY 1").fetchall()
    expired = conn.execute(
        "SELECT COUNT(*) FROM coverage WHERE card_expiry < ?", (TODAY.isoformat(),)).fetchone()[0]
    conn.close()
    print(f"Created {N_PATIENTS} synthetic patients in {DB_PATH}")
    print("Coverage mix:", dict(counts), "| expired cards/policies:", expired)


if __name__ == "__main__":
    main()
