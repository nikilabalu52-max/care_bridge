from datetime import date, timedelta


SYNTHETIC_DISCHARGE_SCENARIOS = {
    "demo-diabetes": {
        "patient_id": "DEMO-DIS-001",
        "patient_name": "Ananya Raman",
        "department": "Endocrinology",
        "diagnoses": {
            "en": "Type 2 diabetes",
            "ta": "வகை 2 நீரிழிவு",
            "ml": "ടൈപ്പ് 2 പ്രമേഹം",
            "hi": "टाइप 2 मधुमेह",
            "te": "టైప్ 2 మధుమేహం",
            "kn": "ಟೈಪ್ 2 ಮಧುಮೇಹ",
        },
        "medications": ["Metformin"],
        "follow_up_activity": "Early follow-up assessment",
        "follow_up_days": 7,
    },
    "demo-heart-failure": {
        "patient_id": "DEMO-DIS-002",
        "patient_name": "Ravi Menon",
        "department": "Cardiology",
        "diagnoses": {
            "en": "Heart failure",
            "ta": "இதய செயலிழப்பு",
            "ml": "ഹൃദയവൈഫല്യം",
            "hi": "हृदय विफलता",
            "te": "గుండె వైఫల్యం",
            "kn": "ಹೃದಯ ವೈಫಲ್ಯ",
        },
        "medications": ["Furosemide", "Lisinopril"],
        "follow_up_activity": "Early follow-up assessment",
        "follow_up_days": 3,
    },
    "demo-pneumonia": {
        "patient_id": "DEMO-DIS-003",
        "patient_name": "Meera Nair",
        "department": "General Medicine",
        "diagnoses": {
            "en": "Pneumonia",
            "ta": "நிமோனியா",
            "ml": "ന്യുമോണിയ",
            "hi": "निमोनिया",
            "te": "న్యుమోనియా",
            "kn": "ನ್ಯುಮೋನಿಯಾ",
        },
        "medications": ["Amoxicillin/clavulanate"],
        "follow_up_activity": "Routine follow-up",
        "follow_up_days": 5,
    },
}


def synthetic_discharge_scenarios():
    today = date.today()
    return [
        {
            "scenario_id": scenario_id,
            "patient_id": scenario["patient_id"],
            "patient_name": scenario["patient_name"],
            "department": scenario["department"],
            "diagnosis": scenario["diagnoses"]["en"],
            "discharge_date": (today - timedelta(days=1)).isoformat(),
            "is_synthetic_demo": True,
        }
        for scenario_id, scenario in SYNTHETIC_DISCHARGE_SCENARIOS.items()
    ]
