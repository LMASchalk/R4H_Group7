from pathlib import Path
import numpy as np
import pandas as pd 
import torch.nn as nn
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from .train_lstm import LSTM_model,load_data

def get_split_xyvisits(split,X,visit_ids):
    # Split X into -> X_train, X_val
    test_ids = split.loc[split["split"] == "test", "visit_occurrence_id"].to_numpy()

    # THe masks that correspond to the X shape
    test_mask = np.isin(visit_ids, test_ids)

    X_test = X[test_mask]

    # Some reindexing to get the right order that corresponds with visit_ids in X for sure
    # set index sets the lookup 
    # Reindex then queries i.e. visit 101,204,104 and then returns in the same order -> outcome binary
    y_by_id = split.set_index("visit_occurrence_id")["outcome_binary"]
    y_test = y_by_id.reindex(visit_ids[test_mask]).to_numpy()
    test_visits = visit_ids[test_mask]
    return X_test,y_test,test_visits

def run(args):
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model_path)
    split_path = Path(args.split)   
    t = args.t

    seed = int(args.seed)

    # For saving later
    savefilename = model_path.stem
    savefilename = f"{savefilename}_predictions.csv"
    output_savepath = output_path / savefilename
    
    # Load in the split
    split = pd.read_csv(split_path)

    # Load the data
    X,visit_ids,feature_names = load_data(input_path,t)

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}")

    # Get checkpoint 
    checkpoint = torch.load(model_path, map_location=device)

    # Rebuild model
    model = LSTM_model(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Get the test specific data and the visit_ids 
    X_test,y_test,test_visits = get_split_xyvisits(split,X,visit_ids)

    # Predict X_test
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)

    with torch.inference_mode():
        probabilities = torch.sigmoid(model(X_test_tensor)).cpu().numpy()    
    
    results = pd.DataFrame({
        "visit_id": test_visits,
        "probability": probabilities,
        "y": y_test
    })

    results.to_csv(output_savepath, index=False)
        