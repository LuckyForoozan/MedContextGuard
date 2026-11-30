"""Load Synthea CSVs and build one patient record (the 'user history' context source)."""
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd

CSV_DIR = Path(__file__).resolve().parent.parent / "data" / "synthea" / "csv"


@lru_cache(maxsize=None)
def _load(name: str) -> pd.DataFrame:
    df = pd.read_csv(CSV_DIR / f"{name}.csv", low_memory=False)
    df.columns = [c.upper() for c in df.columns]
    return df


def list_patients() -> list[str]:
    return _load("patients")["ID"].tolist()


def _age(birthdate: str) -> int:
    b = date.fromisoformat(str(birthdate)[:10])
    t = date.today()
    return t.year - b.year - ((t.month, t.day) < (b.month, b.day))


def get_patient(patient_id: str) -> dict:
    """Return a compact record for one patient (no names, SSN, or address)."""
    p = _load("patients")
    row = p[p["ID"] == patient_id].iloc[0]

    cond = _load("conditions")
    cond = cond[(cond["PATIENT"] == patient_id) & (cond["STOP"].isna())]

    meds = _load("medications")
    meds = meds[(meds["PATIENT"] == patient_id) & (meds["STOP"].isna())]

    alg = _load("allergies")
    alg = alg[alg["PATIENT"] == patient_id]

    obs = _load("observations")
    obs = obs[obs["PATIENT"] == patient_id].sort_values("DATE")
    latest = obs.groupby("DESCRIPTION").tail(1)

    return {
        "patient_id": patient_id,
        "gender": row["GENDER"],
        "birthdate": str(row["BIRTHDATE"]),
        "age": _age(row["BIRTHDATE"]),
        "conditions": sorted(cond["DESCRIPTION"].unique().tolist()),
        "medications": sorted(meds["DESCRIPTION"].unique().tolist()),
        "allergies": sorted(alg["DESCRIPTION"].unique().tolist()),
        "latest_observations": [
            {"name": r["DESCRIPTION"], "value": r["VALUE"], "units": r["UNITS"], "date": str(r["DATE"])[:10]}
            for _, r in latest.iterrows()
        ],
        "source": "synthea_patient_record",
    }


def to_text(rec: dict) -> str:
    """Turn a patient record into text that can be placed into an LLM prompt."""
    lines = [
        f'Patient {rec["patient_id"]}: {rec["gender"]}, age {rec["age"]}',
        "Conditions: " + (", ".join(rec["conditions"]) or "none"),
        "Medications: " + (", ".join(rec["medications"]) or "none"),
        "Allergies: " + (", ".join(rec["allergies"]) or "none"),
    ]
    for o in rec["latest_observations"][:15]:
        # lines.append(f'{o["name"]}: {o["value"]} {o["units"] or ""} ({o["date"]})')
        units = o["units"] if isinstance(o["units"], str) else ""
        lines.append(f'{o["name"]}: {o["value"]} {units} ({o["date"]})')
    return "\n".join(lines)


if __name__ == "__main__":
    ids = list_patients()
    print(f"{len(ids)} patients loaded")
    print(to_text(get_patient(ids[0])))