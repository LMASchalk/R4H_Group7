from pathlib import Path
import numpy as np
import pandas as pd 

def report_missiness(X,feature_names):
    nan_counts = np.isnan(X).sum(axis=(0, 2))  
    total_per_feature = X.shape[0] * X.shape[2]
    nan_report = pd.DataFrame({
        "feature": feature_names,
        "nan_count": nan_counts,
        "total_values": total_per_feature,
        "nan_percent": 100 * nan_counts / total_per_feature,
    }).sort_values("nan_percent", ascending=False)
    print(nan_report.to_string(index=False))


def get_means(X,split, visit_ids,chosen_split = 'train'):
    # Get the mean of each series per visit of the time series. then get the mean of all those means for test,val and training set.
    visit_feature_means = np.nanmean(X, axis=2)
    train_ids = split[split['split'] == chosen_split]['visit_occurrence_id']
    training_means = np.nanmean(visit_feature_means[np.isin(visit_ids, train_ids)],axis=0)
    return training_means

def impute_mean(X,means):
    X = X.copy()
    all_nan_series = np.isnan(X).all(axis=2)
    for feature_idx in range(X.shape[1]):
        # (visit,feature) -> bool 
        missing_visits = all_nan_series[:, feature_idx]
        if missing_visits.any():
            X[missing_visits, feature_idx, :] = means[feature_idx]
    return X

def impute_forward_backward_fill(X):
    # First forward fill then backward. Mind the transpose since otherwise the funcs dont work
    X = X.copy()
    for visit_idx in range(X.shape[0]):
        X[visit_idx] = (
            pd.DataFrame(X[visit_idx].T)
            .ffill()
            .bfill()
            .to_numpy()
            .T
        )    
    return X

def save_3dnpz(output_path,t,X,visit_ids,feature_names):
    savefilename = f"binned_imputed_{t}.npz"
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
    data_filename = f"binned_{t}.npz" 
    data_path = input_path / data_filename 

    # Get all the data
    with np.load(data_path) as data:
        X = data["X"]
        visit_ids = data["visit_ids"]
        feature_names = data["feature_names"]
    
    training_means = get_means(X,split, visit_ids,'train')

    # Report how much np.nan is contained in each feature
    report_missiness(X,feature_names)

    # for every feature. First look if there is all is np nan -> impute mean of the training set specifically
    # If there is a measurement. Forward fill, then backward fill. 
    X = impute_mean(X,training_means)
    print('\nMean imputed in complete empty\n')
    report_missiness(X,feature_names)
    print('\nForward fill proceeded with a backward fill\n')
    X = impute_forward_backward_fill(X)
    report_missiness(X,feature_names)

    # Save the final imputed npz and report 
    save_3dnpz(output_path,t,X,visit_ids,feature_names)
