from pathlib import Path
import os 
import numpy as np
import pandas as pd 
from tqdm.auto import tqdm

def get_candidates(input_path):
    raw_data_names = os.listdir(input_path)      
    candidates = []  
    for name in raw_data_names:
        if name.split("_")[-1] == 'timeseries.parquet':
            candidates.append(name)
    return candidates

def get_t0(df_cohort,visit_id):
    t0 = pd.to_datetime(
    df_cohort.loc[
        df_cohort["visit_occurrence_id"] == visit_id,
        "first_shock_start_time"
    ].iloc[0]
    )
    return t0

def get_data_visit(df, visit_id):
    visit_data = df.loc[
    df["visit_occurrence_id"] == visit_id,
    ["value_as_number", "measurement_datetime"]
    ]
    return visit_data

def get_data_t0_t1(visit_data,t0,t1):
    data_between = visit_data.loc[
        pd.to_datetime(visit_data["measurement_datetime"]).between(t0, t1)
    ]    
    return data_between

def get_visit_binned(visit_data,t,t0, agg):
    # empty array with all the bins
    out = np.full(t, np.nan, dtype=np.float32)    
    
    # Go over all the hours
    for i in range(t):
        t1 = t0 + pd.Timedelta(hours=1)
        data_binned = get_data_t0_t1(visit_data,t0,t1)
        # There is data
        if not data_binned.empty:
            if len(data_binned) == 1:
                out[i] = data_binned["value_as_number"].iloc[0]
            else:
                if agg == 'sum':  
                    out[i] = data_binned["value_as_number"].sum()
                elif agg == 'mean':
                    out[i] = data_binned["value_as_number"].mean()
                else:
                    print('Wrong agg')
        
        t0 = t1
    
    return out

def run(args):
    input_path = Path(args.input)
    output_path = Path(args.output)
    t = int(args.t)

    cohort_filename = f"df_combined_{t}hr.parquet"
    cohort_path = input_path / cohort_filename
    df_cohort = pd.read_parquet(cohort_path)

    # This convention needs to be true
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Gets all the filenames of the timeseries data 
    candidates = sorted(get_candidates(input_path), key=str)
    feature_names = [Path(candidate).stem for candidate in candidates]

    visit_ids = df_cohort["visit_occurrence_id"].unique()
    
    # shape: visits, features, binned data
    X = np.full(
        (len(visit_ids), len(feature_names), t),
        np.nan,
        dtype=np.float32,
    )

    # Get the start points once for all the visits
    visit_t0 = {
        visit_id: get_t0(df_cohort, visit_id)
        for visit_id in visit_ids
    }
    
    # Load each feature file and fill its feature slice in the 3D np array.
    for feature_idx, candidate in enumerate(tqdm(candidates, desc="Features", unit="feature")):
        df_feature = pd.read_parquet(input_path / candidate)

        # Urine should be summed instead of mean. Makes sense.
        if candidate == 'urine_output_timeseries.parquet':
            agg = 'sum'
        else: 
            agg = 'mean'

        print(f"{candidate}: agg = {agg}")
        for visit_idx, visit_id in enumerate(tqdm(visit_ids,desc=feature_names[feature_idx],unit="visit",leave=False,)):
            # Get the binned values for a visit for a feature
            t0 = visit_t0[visit_id]
            visit_data = get_data_visit(df_feature, visit_id)
            binned_values = get_visit_binned(visit_data,t,t0, agg)

            # Fill into the final 3D array
            X[visit_idx, feature_idx, :] = binned_values

    savefilename = f"binned_{t}.npz"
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

