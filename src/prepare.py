"""Load and clean the Medical Appointment No Shows dataset and build model features.

Every feature uses only information available when the appointment is booked or,
for a patient's history, from that patient's EARLIER appointments, so the model
never sees the outcome it is trying to predict.
"""

from pathlib import Path

import pandas as pd

RAW_FILE = Path(__file__).resolve().parent.parent / "data" / "KaggleV2-May-2016.csv"

NUMERIC_FEATURES = [
    "age",
    "lead_days",
    "sms_received",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "disability",
    "prior_appointments",
    "prior_no_show_rate",
]
CATEGORICAL_FEATURES = ["gender", "appointment_weekday", "neighbourhood"]
TARGET = "no_show"


def load_raw(path=RAW_FILE):
    """Read the original CSV exactly as downloaded."""
    return pd.read_csv(path)


def clean(raw):
    """Rename columns, fix types and drop impossible rows."""
    df = raw.rename(
        columns={
            "PatientId": "patient_id",
            "AppointmentID": "appointment_id",
            "Gender": "gender",
            "ScheduledDay": "scheduled_day",
            "AppointmentDay": "appointment_day",
            "Age": "age",
            "Neighbourhood": "neighbourhood",
            "Scholarship": "scholarship",
            "Hipertension": "hypertension",
            "Diabetes": "diabetes",
            "Alcoholism": "alcoholism",
            "Handcap": "handicap_level",
            "SMS_received": "sms_received",
            "No-show": "no_show_label",
        }
    ).copy()

    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"]).dt.tz_localize(None)
    df["appointment_day"] = pd.to_datetime(df["appointment_day"]).dt.tz_localize(None)
    df["patient_id"] = df["patient_id"].astype("int64")

    # Target: 1 = the patient missed the appointment.
    df[TARGET] = (df["no_show_label"].str.strip().str.lower() == "yes").astype(int)

    # Days between booking and the appointment (appointment times are dates only).
    df["lead_days"] = (df["appointment_day"] - df["scheduled_day"].dt.normalize()).dt.days

    # Remove impossible records: negative ages and appointments booked after they happened.
    df = df[(df["age"] >= 0) & (df["age"] <= 110) & (df["lead_days"] >= 0)].copy()

    df["disability"] = (df["handicap_level"] > 0).astype(int)
    df["appointment_weekday"] = df["appointment_day"].dt.day_name()
    return df.reset_index(drop=True)


def add_patient_history(df):
    """Add how many earlier appointments a patient had and how often they missed them.

    Appointments are ordered by appointment date, then booking time, so only the
    patient's past is used. Same-day appointments do not see each other's outcome.
    """
    df = df.sort_values(["patient_id", "appointment_day", "scheduled_day"]).copy()

    # Outcomes known before each appointment's day: cumulative counts up to the previous day.
    day_totals = (
        df.groupby(["patient_id", "appointment_day"])[TARGET]
        .agg(appointments="size", no_shows="sum")
        .groupby(level="patient_id")
        .cumsum()
        .groupby(level="patient_id")
        .shift(1, fill_value=0)
        .reset_index()
    )
    df = df.merge(day_totals, on=["patient_id", "appointment_day"], how="left")
    df["prior_appointments"] = df["appointments"]
    df["prior_no_show_rate"] = (df["no_shows"] / df["appointments"]).where(df["appointments"] > 0, 0.0)
    return df.drop(columns=["appointments", "no_shows"]).reset_index(drop=True)


def build_dataset(path=RAW_FILE):
    """Full pipeline: raw CSV -> clean table with features and target."""
    return add_patient_history(clean(load_raw(path)))


def time_split(df, test_fraction=0.2):
    """Train on earlier appointment dates and test on the latest ones, as a clinic would."""
    days = sorted(df["appointment_day"].unique())
    cutoff = days[int(len(days) * (1 - test_fraction))]
    train = df[df["appointment_day"] < cutoff]
    test = df[df["appointment_day"] >= cutoff]
    return train, test, pd.Timestamp(cutoff)
