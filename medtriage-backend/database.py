import os
from datetime import datetime, timezone
from pymongo import MongoClient

from passwords import ENV_KEY, is_valid_hash

MONGO_URI = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "medtriage_db")

client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
db = client[DB_NAME]

doctors_col = db["doctors"]
patients_col = db["patients"]
signoffs_col = db["signoffs"]
chat_col = db["chat_messages"]
# Append-only audit trail (sign-offs, notes, vitals changes): entries are only ever inserted, never updated.
audit_col = db["audit_log"]


DEMO_STAFF_ID = "MED-402"


INITIAL_PATIENTS = [
    {
        "id": "PT-8841",
        "scenario_id": "SYN-CRISIS",  # synthetic demo scenario (synthetic_scenarios.py), not a real patient
        "initials": "ME",
        "name": "Mahmoud El-Sayed",
        "age": 64,
        "gender": "Male",
        "bed": "ICU Bed 04",
        "vitals": {"sbp": 188, "dbp": 124, "hr": 112, "spo2": 96, "temp": 37.1},
        "default_vitals": {"sbp": 188, "dbp": 124, "hr": 112, "spo2": 96, "temp": 37.1},
    },
    {
        "id": "PT-8829",
        "scenario_id": "SYN-SHOCK",  # synthetic demo scenario (synthetic_scenarios.py), not a real patient
        "initials": "FH",
        "name": "Fatma Hassan",
        "age": 58,
        "gender": "Female",
        "bed": "Cardiac Ward Bed 12",
        "vitals": {"sbp": 84, "dbp": 50, "hr": 128, "spo2": 89, "temp": 36.4},
        "default_vitals": {"sbp": 84, "dbp": 50, "hr": 128, "spo2": 89, "temp": 36.4},
    },
    {
        "id": "PT-8790",
        "scenario_id": "SYN-STAGE2",  # synthetic demo scenario (synthetic_scenarios.py), not a real patient
        "initials": "KA",
        "name": "Kareem Adel",
        "age": 45,
        "gender": "Male",
        "bed": "Telemetry Ward Bed 07",
        "vitals": {"sbp": 154, "dbp": 92, "hr": 96, "spo2": 97, "temp": 37.0},
        "default_vitals": {"sbp": 154, "dbp": 92, "hr": 96, "spo2": 97, "temp": 37.0},
    },
    {
        "id": "PT-8755",
        "scenario_id": "SYN-STABLE",  # synthetic demo scenario (synthetic_scenarios.py), not a real patient
        "initials": "NT",
        "name": "Nourhan Tarek",
        "age": 31,
        "gender": "Female",
        "bed": "General Ward Bed 19",
        "vitals": {"sbp": 118, "dbp": 76, "hr": 74, "spo2": 99, "temp": 36.8},
        "default_vitals": {"sbp": 118, "dbp": 76, "hr": 74, "spo2": 99, "temp": 36.8},
    },
]


# Four more synthetic beds for the v2 screens (UI demo only; never in training, evaluation or reported results).
DEMO_BEDS = [
    {
        "id": "PT-8802",
        "scenario_id": "SYN-FEVER",
        "initials": "SI",
        "name": "Salma Ibrahim",
        "age": 72,
        "gender": "Female",
        "bed": "General Ward Bed 21",
        "vitals": {"sbp": 120, "dbp": 78, "hr": 104, "spo2": 95, "temp": 38.4},
        "default_vitals": {"sbp": 120, "dbp": 78, "hr": 104, "spo2": 95, "temp": 38.4},
    },
    {
        "id": "PT-8811",
        "scenario_id": "SYN-NOSIGNAL",
        "initials": "YN",
        "name": "Youssef Nabil",
        "age": 52,
        "gender": "Male",
        "bed": "Telemetry Ward Bed 09",
        "vitals": {"sbp": 122, "dbp": 78, "hr": 76, "spo2": 97, "temp": 36.7},
        "default_vitals": {"sbp": 122, "dbp": 78, "hr": 76, "spo2": 97, "temp": 36.7},
    },
    {
        "id": "PT-8823",
        "scenario_id": "SYN-STABLE-2",
        "initials": "AS",
        "name": "Adham Samir",
        "age": 67,
        "gender": "Male",
        "bed": "General Ward Bed 23",
        "vitals": {"sbp": 128, "dbp": 80, "hr": 78, "spo2": 96, "temp": 36.6},
        "default_vitals": {"sbp": 128, "dbp": 80, "hr": 78, "spo2": 96, "temp": 36.6},
    },
    {
        "id": "PT-8836",
        "scenario_id": "SYN-STABLE-3",
        "initials": "HM",
        "name": "Hana Mostafa",
        "age": 39,
        "gender": "Female",
        "bed": "Cardiac Ward Bed 14",
        "vitals": {"sbp": 122, "dbp": 80, "hr": 70, "spo2": 98, "temp": 36.7},
        "default_vitals": {"sbp": 122, "dbp": 80, "hr": 70, "spo2": 98, "temp": 36.7},
    },
]


def seed_database():
    """Create indexes and seed initial doctors and patients if empty."""
    doctors_col.create_index("email", unique=True)
    doctors_col.create_index("staff_id", unique=True)
    patients_col.create_index("id", unique=True)
    signoffs_col.create_index("patient_id", unique=True)
    chat_col.create_index("patient_id")
    audit_col.create_index([("patient_id", 1), ("at", 1)])

    if doctors_col.count_documents({}) == 0:
        doctors_col.insert_one(
            {
                "staff_id": DEMO_STAFF_ID,
                "email": "dr.ahmed.mansour@hospital.med.eg",
                "name": "Dr. Ahmed Mansour",
                "department": "Hemodynamic & ICU Monitoring",
                "password_hash": None,  # set below from DEMO_PASSWORD_HASH; without it nobody can sign in
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    # The demo password is configured outside the source code (python passwords.py writes the hash to .env).
    configured = (os.getenv(ENV_KEY) or "").strip()
    if is_valid_hash(configured):
        doctors_col.update_one({"staff_id": DEMO_STAFF_ID}, {"$set": {"password_hash": configured}})
    elif configured:
        print(f"[auth] {ENV_KEY} is not a valid hash and was ignored. Create one with: python passwords.py")

    if patients_col.count_documents({}) == 0:
        patients_col.insert_many(INITIAL_PATIENTS)

    # Idempotent: add the v2 demo beds to older databases too. Existing patients are never modified here.
    for p in DEMO_BEDS:
        patients_col.update_one({"id": p["id"]}, {"$setOnInsert": p}, upsert=True)

    # Idempotent: tag the seeded demo beds with their synthetic scenario id (also for older databases).
    for p in INITIAL_PATIENTS:
        patients_col.update_one(
            {"id": p["id"], "scenario_id": {"$exists": False}},
            {"$set": {"scenario_id": p["scenario_id"]}},
        )
