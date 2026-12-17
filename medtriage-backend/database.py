import hashlib
import os
from datetime import datetime, timezone
from pymongo import MongoClient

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


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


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
                "staff_id": "MED-402",
                "email": "dr.ahmed.mansour@hospital.med.eg",
                "name": "Dr. Ahmed Mansour",
                "department": "Hemodynamic & ICU Monitoring",
                "password_hash": hash_password("123456"),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    if patients_col.count_documents({}) == 0:
        patients_col.insert_many(INITIAL_PATIENTS)

    # Idempotent: tag the seeded demo beds with their synthetic scenario id (also for older databases).
    for p in INITIAL_PATIENTS:
        patients_col.update_one(
            {"id": p["id"], "scenario_id": {"$exists": False}},
            {"$set": {"scenario_id": p["scenario_id"]}},
        )
