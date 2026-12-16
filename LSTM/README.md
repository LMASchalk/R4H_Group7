# How to use
## Setup environment
Python 3.8> 
```bash
python -m pip install -r requirements.txt
```
## Pipeline overview

First features need to be extracted using the notebook CohortGeneration.ipynb. This requires access to the AmsterdamUMCdb (https://github.com/AmsterdamUMC/AmsterdamUMCdb). The workflow is as follows:

1. **Clean raw data** with `clean_data`.

python main.py clean_data --input data/raw --output data --t 3/6/9/12
This assumes you have extracted the features using CohortGeneration.ipynb and saved them in data/raw. This also binnes the data in hourly bins.

2. **Impute missing values** with `impute_data`.

python main.py impute_data --input data --output data/processed --split split_12hr.csv --t 12

3. **Z-normalize the data** with `znorm`.

python main.py znorm --input data/processed --output data/processed --split split_12hr.csv --t 12

4. **Train the LSTM** with `train_lstm`.

python main.py train_lstm --data_dir data/processed --output_dir data/models --split split_12hr.csv --t 12 --epochs 50 --batchsize 32 --lr 0.001

5. **Predict on the test set** with `predict`.

python main.py predict --model_path data/models/LSTM_12.pt --input data/processed --output data/models --split split_12hr.csv --t 12

