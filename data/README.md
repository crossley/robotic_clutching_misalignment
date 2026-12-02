# Data

The data are not included in this repository. De-identified data can
be requested from the corresponding author, David M. Kaplan
(david.kaplan@mq.edu.au). Save the file as `data/clutching_trials.csv`.

One row per trial: 40 participants x 10 trials = 400 rows. The code
uses these columns (any others are ignored):

| Column             | Description                                          |
|--------------------|------------------------------------------------------|
| `participant`      | Participant ID (integer, 1-40)                       |
| `group`            | Condition: `Aligned`, `X-misaligned` (horizontal), `Y-misaligned` (depth) or `Z-misaligned` (vertical) |
| `trial`            | Trial number, 1-10                                   |
| `completion_time`  | Trial completion time (s)                            |
| `drops`            | Number of ring drops on the trial                    |
| `tip_path_m`       | Cumulative instrument-tip path length, CIPL (m), both instruments |
| `angular_path_deg` | Combined instrument angular path, CIAP (deg), both instruments |

Participant 11's CIAP values on trials 8 and 9 (4.89 deg; all other
trials 584-3276 deg) are implausible and are treated as missing by
`model.py`.
