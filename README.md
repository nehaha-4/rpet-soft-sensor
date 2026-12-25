# rPET soft sensor, early warning and setpoint advisor

A machine-learning system for a recycled PET (rPET) extrusion line. It estimates resin quality every five minutes, between lab tests that arrive hours apart, warns of equipment faults hours ahead, and recommends dryer and extruder temperatures that keep the resin in spec.

**[Open the live demo](https://rpet-soft-sensor-gtp2vva8tu6xl9hnsmzlm2.streamlit.app)** and choose "Look around without an account". It may take a minute to wake up if nobody has used it recently.

> **The rPET data is simulated.** I wrote the plant simulator. Its constants, the 0.72 dL/g quality limit and the "operator" behaviour are my assumptions, not measurements from any company or real line. This is a personal project and is not affiliated with any company. The soft-sensor method is also tested on real refinery data, below.

## The problem

Intrinsic viscosity (IV) tells you how long the polymer chains are, and so how strong the resin is. Two things shorten the chains during extrusion: leftover moisture and heat. Flake quality changes from lot to lot, but the lab measures IV only every 4 hours and reports 90 minutes later. In between, operators are working blind.

## Results

**Soft sensor.** Ten independent simulated plants, trained on 75 days each and tested on the last 30.

| Method | Error against true IV (RMSE, dL/g) |
|---|---|
| Hold the last lab value | 0.0134 |
| Gradient boosting + lab update | 0.0069 |
| Ridge + lab update | 0.0054 |
| **Physics-shaped ridge + lab update** | **0.0053** |

- Error is 60% lower than relying on the last lab value.
- It catches 71% of off-spec time, against 42% for the last lab value, with fewer false alarms (3% against 10%).
- The 90% prediction interval contained 90.4% of the test lab results.

**Setpoint advisor.** Ten 30-day scenarios not used for training or tuning. Every policy sees the same feed, weather and noise.

| Policy | Off-spec product | Energy (kWh/kg) |
|---|---|---|
| Simulated operator habits | 13.0% | 0.3868 |
| Best fixed setpoint, 163 °C / 277 °C | 11.3% | 0.3864 |
| **Advisor** | **5.3%** | **0.3863** |

Off-spec product fell by 59% at practically the same energy use, and it fell in all ten scenarios. The energy change (−0.1%) is too small to claim as a saving. The benefit here is quality.

**Early warning.** Thirty runs per fault, plus twelve healthy 30-day runs, none used for tuning. Notice is the time between the alarm and the fault becoming a real problem.

| Fault | Learned model: warned in time | Median notice | Fixed limits: warned in time | Median notice |
|---|---|---|---|---|
| Clogging melt filter | 30 of 30 | 11.9 h | 30 of 30 | 2.9 h |
| Failing barrel heater | 30 of 30 | 15.0 h | 30 of 30 | 13.7 h |
| Faulty melt temperature sensor | 28 of 29 | 4.9 h | 11 of 29 | none |

The learned model raised 1 false alarm in 12 healthy months, against 5 for fixed limits. Faults here develop over 12 to 36 hours; a sudden failure would give less notice.

**Real data.** The same soft-sensor method on the debutanizer column benchmark, measured on a real refinery column. The model sees one target value in ten, delayed as on the plant. Values are scaled 0 to 1.

| Method | RMSE on the last 894 samples |
|---|---|
| Hold the last lab value | 0.165 |
| Model alone | 0.127 |
| **Model + lab update** | **0.080** |

Error is 51% lower than holding the last value. Its 90% interval was wider than needed and covered 95% of the samples. This shows the method works on real plant data. It does not validate the rPET results.

**More real data.** In a public PLA extrusion trial, chain length fell when the machine ran slower and when the barrel was hotter. The simulator uses the same rule. PLA is a different plastic, so this supports the rule and not its exact numbers. [How the simulator compares with published values](docs/REAL_VALUES.md) lists what is sourced and what is assumed.

## Report on any plant data

Upload a CSV or Excel file with one quality column and some sensor columns. The app writes a plain-language report with graphs: what happened, when, what was different at the time, and problems in the data. It trains a new model on that file, tests it on the last 30% of results, and says so when there are too few results or the sensors do not predict quality. Three examples are built in: 1,000 real moulding batches, the refinery column and the simulated line.

The report describes what changed at the same time as quality. It does not prove a cause. It downloads as a PDF or a web page.

## Accounts and access

| | Visitor | User | Admin |
|---|---|---|---|
| Try the examples and make reports | Yes | Yes | Yes |
| Save, open and compare reports | No | Own only | Everyone's |
| Activity history | No | Own only | Everyone's |
| Manage users and AI settings | No | No | Yes |

- Access rules are enforced in the data layer (`store.py`), not only by hiding buttons, and are covered by tests.
- Passwords are stored as salted scrypt hashes. Five wrong tries lock a name for five minutes. Blocking a user ends their session.
- An admin opening another user's report is recorded in the history.
- On first start, the app prints a setup code in the terminal, which is needed to create the admin account. To skip that step on a server, set `RPET_ADMIN_PASSWORD`.
- Everything is stored in `data/app.db`, which is not encrypted, so anyone who can open that file on the computer can read the reports in it. A public server also needs HTTPS and permanent storage.

## How it works

```
sensors ──> soft sensor ──> IV now ± interval ──> advisor ──> dryer and barrel setpoints
                ▲                                    ▲
     lab results (90 min late)        learned IV and energy response
```

1. **Simulator** (`rpet_iv/simulator.py`, `physics.py`). Dryer, extruder and die at 5-minute steps, with changing feed lots, sensor drift, noise and lab delay. The models never import the physics file.
2. **Soft sensor** (`rpet_iv/soft_sensor.py`). Ridge regression on log pressure, log torque, log throughput and inverse melt temperature. Each lab result then corrects slow drift, but only once it would really have arrived.
3. **Prediction interval.** Split conformal prediction on 15 held-out days.
4. **Advisor** (`rpet_iv/advisor.py`). Every 30 minutes it takes the lowest-energy settings whose predicted IV stays above the limit plus a safety margin. The dryer takes hours to act, so the barrel, which takes minutes, covers the gap.

5. **Early warning** (`rpet_iv/early_warning.py`). Learns what each signal should read on a healthy line, then flags slow departures. Which signal departs names the likely fault.
6. **Reasons** (`explain_change`). The model is linear, so each change in the estimate splits exactly into the signals behind it.
7. **Report** (`rpet_iv/report.py`). Works on any plant table and produces one self-contained HTML file.
8. **App** (`app.py`, `views/`, `store.py`). Pages, accounts, saved reports and activity history.

## Run it

```
python -m venv .venv
.venv\Scripts\activate            # Windows. On Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py              # dashboard
python -m pytest                  # 33 tests, under a minute
python scripts/run_fault_tests.py            # early-warning results
python scripts/real_data_benchmark.py        # downloads the refinery data (300 KB)
python scripts/run_experiments.py --quick    # two seeds each, a few minutes
python scripts/run_experiments.py            # sensor and advisor results, 10 minutes or more
```

## What I learned from what went wrong

- **The first advisor did no better than a fixed setpoint.** It drove the dryer and barrel to temperatures the plant had never run, where the learned curves were wrong. Limiting it to the range seen in history fixed that.
- **The first fault detector raised up to 12 false alarms a month.** Harmless instrument drift looked like a fault. Measuring each signal against its own recent level, and setting the threshold on separate healthy runs, fixed that.
- **The more complex model lost.** With about 450 lab samples, gradient boosting was worse than ridge regression. The physics-shaped features improved ridge by only about 1%.

## Limits

- The simulator is simpler than a real line, and the sensor and advisor were tested on the same kind of plant they were trained on. Real performance would have to be measured on real data.
- Operator behaviour is a simple rule I made up. A better-run plant would leave less to gain.
- The sensor cannot fully separate low IV from contamination, because both thin the melt. Lab feedback only partly corrects this.
- A sudden bad feed lot can still go off-spec before the settings take effect.

## Data and background reading

The two public plastics datasets are in [`datasets/`](datasets/README.md), with credits. Both are CC BY 4.0.

- Fortuna, Graziani and Xibilia, "Soft sensors for product quality monitoring in debutanizer distillation columns", *Control Engineering Practice* 13 (2005) 499–508. Source of the refinery data, downloaded from [this public copy](https://github.com/mimikousi/sample_data). The original file is not stored here, only the scaled test results in `results/real_data_trace.csv`.
- Cusano et al., [Rheology of Recycled PET](https://pmc.ncbi.nlm.nih.gov/articles/PMC10179504/), *Materials* 2023. Mark-Houwink relation, melt viscosity scaling with molar mass to the power 3.4, and the effect of moisture.
- Perera, Li and Abeykoon, [Machine learning enhanced grey box soft sensor for melt viscosity prediction](https://pmc.ncbi.nlm.nih.gov/articles/PMC11830027/), *Scientific Reports* 2025. The authors note their sensor cannot detect changes in the material itself, which is the case this project targets with lab feedback.
- Plastics Technology, [How to keep moisture away from your APET sheet line](https://ptonline.com/articles/tips-and-techniques-how-to-keep-moisture-away-from-your-apet-sheet-line). Typical drying conditions and moisture targets.
