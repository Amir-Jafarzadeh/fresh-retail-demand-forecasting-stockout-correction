#!/usr/bin/env bash
# I put all the steps in one script in order to run the whole project with one command.
# It took about 30 minutes on a 4-core CPU.
# I stop at the first error, because the next steps need the files from the steps before.
set -euo pipefail
# I go to the src folder because the scripts import each other from there.
cd "$(dirname "$0")/src"
# I hid the Python warnings in order to keep the output easy to read.
export PYTHONWARNINGS=ignore
# First I prepare the data: load and check it, then correct the stockouts.
python s01_prepare_data.py
python s02_stockout_correction.py
# I delete the saved arrays because they could be from an older run.
rm -f ../data/processed/panel.npz
# Then I train the models.
python s03_ml_models.py
# I use one thread per process here because step 4 already runs 4 processes and more threads made it slower.
# 2000 is the number of series in the sample.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python s04_stat_models.py 2000
python s05_lstm.py
# At the end I score all the models and make the tables and charts.
python s06_evaluate.py
# I split the errors into waste and missed demand after that, because it needs the scores from step 6.
python s07_waste_service.py
