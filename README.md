# Predicting Missed Medical Appointments

About one in five medical appointments in this dataset is missed. Each missed visit wastes a
clinic slot and delays a patient's care. This project predicts **which appointments are likely
to be missed**, so a clinic can spend its limited reminder calls on the patients most at risk.

Data: the public [Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments)
dataset, 110,527 appointments for 62,299 patients in Vitória, Brazil (April–June 2016).

## Results

The models are trained on appointments before 1 June 2016 and tested on the 26,449
appointments from 1 June onwards, the way a clinic would use them: learn from the past,
predict the coming days.

| Model | ROC-AUC | PR-AUC | Brier score | No-shows caught by calling the top 20% |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.674 | 0.299 | 0.241 | 34% |
| Gradient-boosted trees | **0.729** | **0.338** | **0.136** | **37%** |

- **Reminder targeting:** calling the 20% of patients the model rates riskiest reaches 37% of
  all no-shows, almost twice the 20% that random calls would reach.
- **Calibrated probabilities:** predicted risks match observed no-show rates closely, so a
  "30% risk" can be used directly in scheduling decisions (see `reports/figures/calibration.png`).
- **Biggest single signal:** same-day bookings are almost always kept (about 5% no-shows),
  while appointments booked weeks ahead are missed about 30% of the time.

![No-show rate by booking lead time](reports/figures/no_show_by_lead_time.png)

### Does it work equally well for everyone?

| Group | Test appointments | No-show rate | ROC-AUC |
|---|---|---|---|
| Age 0–17 | 6,498 | 20.1% | 0.730 |
| Age 18–39 | 7,375 | 21.6% | 0.732 |
| Age 40–64 | 8,952 | 16.2% | 0.704 |
| Age 65+ | 3,624 | 14.6% | 0.664 |
| Female | 17,314 | 18.3% | 0.726 |
| Male | 9,135 | 18.8% | 0.735 |

Performance is similar across genders but **weaker for patients aged 65 and over**. A clinic
using this model should not rely on it alone for older patients; improving it for that group
is an open next step.

## Method

- **Cleaning:** removed 11 impossible records (negative ages, appointments booked after they
  took place).
- **Features:** age, gender, neighbourhood, weekday, days between booking and appointment,
  SMS reminder sent, welfare programme enrolment, recorded conditions (hypertension, diabetes,
  alcoholism, disability), and the patient's own history: number of earlier appointments and
  share of them missed.
- **No data leakage:** a patient's history uses only appointments on earlier days, and the
  test period comes strictly after the training period. Unit tests check both.
- **Models:** class-weighted logistic regression as an interpretable baseline, and
  scikit-learn's histogram gradient boosting with native categorical handling.

## Limitations

- One city in 2016; patterns may differ in other health systems.
- The dataset has no reason for the visit, doctor or distance to the clinic, which likely
  matter.
- The SMS flag is not randomised, so the data cannot show whether reminders *cause* fewer
  no-shows.

## Run it

```bash
pip install -r requirements.txt
# put KaggleV2-May-2016.csv in data/ (see data/README.md)
python -m pytest -q          # unit tests
python -m src.train          # trains both models, writes reports/metrics.json and figures
```

```
src/prepare.py    cleaning, features, patient history, time-based split
src/train.py      models, evaluation, subgroup check, figures
tests/            unit tests for cleaning, leakage and the split
reports/          metrics.json and figures from the latest run
```
