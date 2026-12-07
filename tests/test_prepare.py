import pandas as pd

from src.prepare import add_patient_history, clean, time_split


def raw_rows():
    return pd.DataFrame(
        {
            "PatientId": [1, 1, 1, 2, 2],
            "AppointmentID": [10, 11, 12, 20, 21],
            "Gender": ["F", "F", "F", "M", "M"],
            "ScheduledDay": [
                "2016-04-01T08:00:00Z",
                "2016-04-05T09:00:00Z",
                "2016-04-20T10:00:00Z",
                "2016-04-02T08:00:00Z",
                "2016-05-01T08:00:00Z",
            ],
            "AppointmentDay": [
                "2016-04-04T00:00:00Z",
                "2016-04-10T00:00:00Z",
                "2016-04-25T00:00:00Z",
                "2016-04-02T00:00:00Z",
                "2016-04-30T00:00:00Z",  # booked after it happened -> dropped
            ],
            "Age": [30, 30, 30, 70, 70],
            "Neighbourhood": ["A", "A", "A", "B", "B"],
            "Scholarship": [0, 0, 0, 1, 1],
            "Hipertension": [0, 0, 0, 1, 1],
            "Diabetes": [0, 0, 0, 0, 0],
            "Alcoholism": [0, 0, 0, 0, 0],
            "Handcap": [0, 0, 0, 2, 2],
            "SMS_received": [0, 1, 1, 0, 0],
            "No-show": ["Yes", "No", "No", "No", "Yes"],
        }
    )


def test_clean_builds_target_and_drops_impossible_rows():
    df = clean(raw_rows())
    assert len(df) == 4
    assert df["no_show"].tolist() == [1, 0, 0, 0]
    assert df["lead_days"].tolist() == [3, 5, 5, 0]
    assert df.loc[df["patient_id"] == 2, "disability"].iloc[0] == 1


def test_history_uses_only_earlier_appointments():
    df = add_patient_history(clean(raw_rows()))
    p1 = df[df["patient_id"] == 1].sort_values("appointment_day")
    assert p1["prior_appointments"].tolist() == [0, 1, 2]
    assert p1["prior_no_show_rate"].tolist() == [0.0, 1.0, 0.5]


def test_time_split_keeps_test_after_train():
    df = add_patient_history(clean(raw_rows()))
    train, test, cutoff = time_split(df, test_fraction=0.34)
    assert train["appointment_day"].max() < cutoff <= test["appointment_day"].min()
