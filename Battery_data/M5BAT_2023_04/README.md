# M5BAT battery storage measurements, April 2023

Lucas Koltermann, Mauricio Eduardo Celi Cortés, Sebastian Zurmühlen, Jonas van Ouwerkerk and Dirk Uwe Sauer (2024). *M5BAT Large-Scale Battery Storage System Dataset: Evaluation Operation Report 04/2023*. RWTH Aachen University, version 1. [Original dataset and report](https://doi.org/10.18154/RWTH-2024-04895). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The raw measurements were published by RWTH Aachen. The archive was split into binary parts without altering its contents. Derived files are new time summaries of these data, distributed under the same licence. Cite the original creators and DOI when reusing the files. No endorsement is implied.

## Restore the raw data

Run `python3 restore.py` from this folder after downloading all 33 parts. The script reassembles the original M5BAT_04-2023_RAW.zip and checks its SHA-256 digest. The ZIP uses Deflate64. Use 7-Zip or a compatible unzip installation. For a single-file download use the [RWTH source](https://publications.rwth-aachen.de/record/985923/files/M5BAT_04-2023_RAW.zip).

The archive contains Batt1.csv to Batt10.csv and BESS.csv, each with 2,592,000 one-second rows. BESS is the grid meter. The [operation report](https://publications.rwth-aachen.de/record/985923/files/Report_04-2023.pdf) describes units, signs and operating modes. SHA256SUMS lists the digest of each part and derived file.

## Derived files

* m5bat_days.csv counts hours by day with at least one inverter at or above 200 kvar in magnitude. The joint hours also require a simultaneous grid reading at or below 25 kvar in magnitude.
* m5bat_coincidence.csv varies both thresholds. Each second counts once. The opposing-flow share counts qualifying seconds when the positive and negative readings each sum to at least 100 kvar in magnitude. The weekly minimum uses four consecutive seven-day blocks from April 1.
* m5bat_units.csv counts the high-reactive-power hours for each inverter. Low-active-power subsets use absolute active power up to 25 kW. Absolute DC power in kW is computed as the absolute product of the recorded current and voltage channels divided by 100000.
* m5bat_daily.csv and m5bat.json report daily and monthly power statistics. Loading is the mean of apparent power raised to 2.1, with signed powers averaged first for longer blocks. These derived indicators do not measure degradation, failure rates or insurance payments.

Only observations for April 2023 are represented. The thresholds are illustrative and do not define overloads.
