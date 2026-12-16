from pathlib import Path
import numpy as np
import pandas as pd 
import torch.nn as nn
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

def load_data(data_dir,t):
    # Load in the data
    data_filename = f"binned_imputed_znorm_{t}.npz" 
    data_path = data_dir / data_filename 

    # Get all the data
    with np.load(data_path) as data:
        X = data["X"]
        visit_ids = data["visit_ids"]
        feature_names = data["feature_names"] 
    return X,visit_ids,feature_names

def get_split_xy(split,X,visit_ids):
    # Split X into -> X_train, X_val
    train_ids = split.loc[split["split"] == "train", "visit_occurrence_id"].to_numpy()
    
    val_ids = split.loc[split["split"] == "val", "visit_occurrence_id"].to_numpy()

    # THe masks that correspond to the X shape
    train_mask = np.isin(visit_ids, train_ids)
    val_mask = np.isin(visit_ids, val_ids)

    X_train = X[train_mask]
    X_val = X[val_mask]
    
    # Some reindexing to get the right order that corresponds with visit_ids in X for sure
    # set index sets the lookup 
    # Reindex then queries i.e. visit 101,204,104 and then returns in the same order -> outcome binary
    y_by_id = split.set_index("visit_occurrence_id")["outcome_binary"]
    y_train = y_by_id.reindex(visit_ids[train_mask]).to_numpy()
    y_val = y_by_id.reindex(visit_ids[val_mask]).to_numpy()
    return X_train,X_val,y_train,y_val

def LSTM_model(input_size, hidden_size, num_layers):
    class LSTMModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
            )
            self.output = nn.Linear(hidden_size, 1)

        def forward(self, X):
            _, (hidden, _) = self.lstm(X)
            return self.output(hidden[-1]).squeeze(-1)
    return LSTMModel()

def get_auc(model, loader, device):
    # Calculate ROC AUC 
    model.eval()
    all_scores, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            scores = model(X_batch.to(device))
            all_scores.append(scores.cpu().numpy())
            all_labels.append(y_batch.numpy())

    return roc_auc_score(np.concatenate(all_labels), np.concatenate(all_scores))

def run(args):
    data_dir = Path(args.data_dir)
    output_path = Path(args.output_dir)
    split_path = Path(args.split)
    t = int(args.t)

    # To save the final model to 
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_filename = f"LSTM_{t}.pt"
    output_file_path = output_path / output_filename

    # Hyperparameters
    epochs = args.epochs
    batch_size = args.batchsize
    lr = args.lr
    hidden_size=args.hiddensize
    num_layers=args.numlayer

    # Reproducability
    seed = args.seed
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}")

    # Load in the split
    split = pd.read_csv(split_path)

    # Load in the data 
    X,visit_ids,feature_names = load_data(data_dir,t)

    # retrieve y_train, y_val from split['outcome_binary']
    X_train,X_val,y_train,y_val = get_split_xy(split,X,visit_ids)

    # Dataloader
    train_data = TensorDataset(torch.tensor(X_train, dtype=torch.float32),torch.tensor(y_train, dtype=torch.float32))
    val_data = TensorDataset(torch.tensor(X_val, dtype=torch.float32),torch.tensor(y_val, dtype=torch.float32))
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    # Generic LSTM model.
    model = LSTM_model(X_train.shape[2], hidden_size, num_layers).to(device)

    # Optimizer and loss function choices
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_function = torch.nn.BCEWithLogitsLoss()

    # Training loop
    best_auc = -1.0
    for epoch in range(1, epochs + 1):
        model.train()

        # Batch, backprop 
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            # Reset gradient from previous batch
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = loss_function(logits, y_batch)
            # Gradients
            loss.backward()
            # use gradients to update parameters
            optimizer.step()

        auc = get_auc(model, val_loader, device)
        print(f"Epoch {epoch}/{epochs}: val AUC {auc:.3f}")

        # Save best checkpoint.
        if auc > best_auc:
            best_auc = auc
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_auc": auc,
                # To easily load in the model for prediction later            
                "model_config": {
                    "input_size": X_train.shape[2],
                    "hidden_size": hidden_size,
                    "num_layers": num_layers,
            }
            }
            print(f"Best at {epoch}")
            torch.save(checkpoint,output_file_path)
    

   


