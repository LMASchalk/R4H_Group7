"""BigQuery access for the cohort scripts: every query is dry-run first and capped at 15 GiB."""
import os

from google.cloud import bigquery

PROJECT = os.environ.get("BQ_PROJECT")
if not PROJECT:
    raise SystemExit("set BQ_PROJECT to your BigQuery billing project (and BQ_DATASET to a dataset of your own)")
DATASET = f"{PROJECT}.{os.environ.get('BQ_DATASET', 'aki_shock')}"
SOURCE = "amsterdamumcdb.version1_5_0"
MAX_GIB = 15

client = bigquery.Client(project=PROJECT, location="EU")


def _config(params, dry):
    qp = [bigquery.ArrayQueryParameter(n, t, v) if isinstance(v, list) else bigquery.ScalarQueryParameter(n, t, v)
          for n, t, v in params]
    cfg = bigquery.QueryJobConfig(default_dataset=SOURCE, query_parameters=qp, dry_run=dry, use_query_cache=not dry)
    if not dry:
        cfg.maximum_bytes_billed = MAX_GIB * 2**30
    return cfg


def fetch(queries, dry=False):
    out = {}
    for name, (sql, params) in queries.items():
        gib = client.query(sql, job_config=_config(params, True)).total_bytes_processed / 2**30
        if gib > MAX_GIB:
            raise RuntimeError(f"{name} would read {gib:.1f} GiB, above the {MAX_GIB} GiB cap")
        if dry:
            print(f"{name}: {gib:.2f} GiB")
        else:
            out[name] = client.query(sql, job_config=_config(params, False)).to_dataframe()
    return out


def upload(df, name):
    ds = bigquery.Dataset(DATASET)
    ds.location = "EU"
    client.create_dataset(ds, exists_ok=True)
    cfg = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    client.load_table_from_dataframe(df, f"{DATASET}.{name}", job_config=cfg).result()
