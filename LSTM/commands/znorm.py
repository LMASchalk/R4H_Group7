from pathlib import Path
import numpy as np
import pandas as pd 

def get_train_sample_mask(split,visit_ids):
    train_ids = split.loc[split["split"] == "train", "visit_occurrence_id"]
    train_mask = np.isin(visit_ids, train_ids)
    return train_mask

def save_3dnpz(output_path,t,X,visit_ids,feature_names):
    savefilename = f"binned_imputed_znorm_{t}.npz"
    output_path_save = output_path / savefilename
    with output_path_save.open("wb") as f:
        np.savez_compressed(
            f,
            X=X,
            visit_ids=np.asarray(visit_ids),
            feature_names=np.asarray(feature_names),
        )

    print(f"Saved binned data to: {output_path_save}")
    print(f"Array shape (visits, features, bins): {X.shape}")

def run(args):
    input_path = Path(args.input)
    output_path = Path(args.output)
    split_path = Path(args.split)
    t = int(args.t)

    # Load in the split
    split = pd.read_csv(split_path)

    # Load in the data
    data_filename = f"binned_imputed_{t}.npz" 
    data_path = input_path / data_filename 

    # Get all the data
    with np.load(data_path) as data:
        X = data["X"]
        visit_ids = data["visit_ids"]
        feature_names = data["feature_names"]

    # bool mask of the training samples
    train_mask = get_train_sample_mask(split,visit_ids)

    # Z norm =  X - u (mean) / o (sd)
    z_mean = X[train_mask].mean(axis=(0, 2))
    z_std = X[train_mask].std(axis=(0, 2))

    # so it dont break at /0
    z_std[z_std == 0] = 1.0

    # Apply z score formula
    X_normalized = (X - z_mean[None, :, None]) / z_std[None, :, None]
    save_3dnpz(output_path,t,X_normalized,visit_ids,feature_names)

    # Save for later when there might be new data to predict on at inference to make the transformation. (Our case the data is already transformed for the test but whatever)
    savename = f"normalization_stats_{t}.npz"
    np.savez(
        output_path / savename,
        z_mean=z_mean,
        z_std=z_std,
        feature_names=feature_names,
    )