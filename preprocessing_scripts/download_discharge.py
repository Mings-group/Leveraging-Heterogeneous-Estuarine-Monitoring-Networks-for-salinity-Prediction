import pandas as pd
import numpy as np
import requests
import io

# =========================================================
# CONFIG
# =========================================================

SITES = ["01463500", "01474500"]

START_DT = "2000-01-01"
END_DT   = "2025-12-31"

PARAMS_TO_KEEP = {"00060"}

FLAGS_TO_DROP = {"e", "&", "E", "P", "<", ">", "1", "2"}

PROP_OBS_REQUIRED = 0.05

PRMS_FILE = "sntemp_inputs_outputs_drb.csv"

PRMS_SEGMENTS = {
    "01463500": 1498,
    "01474500": 2338
}

# =========================================================
# 1. FETCH USGS IV DATA
# =========================================================

def fetch_usgs_iv(site):
    url = (
        "https://waterservices.usgs.gov/nwis/iv/"
        f"?format=rdb&sites={site}&startDT={START_DT}&endDT={END_DT}"
    )
    r = requests.get(url)
    r.raise_for_status()
    return r.text


# =========================================================
# 2. PARSE RDB
# =========================================================

def parse_rdb(text):
    lines = [l for l in text.split("\n") if not l.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="\t")
    df = df.drop(index=0, errors="ignore")
    return df


# =========================================================
# 3. FLAG CLEANING
# =========================================================

def apply_flags(df):
    flag_cols = [c for c in df.columns if c.endswith("_cd")]

    for fcol in flag_cols:
        dcol = fcol.replace("_cd", "")

        if dcol in df.columns:
            df[dcol] = np.where(df[fcol].isin(FLAGS_TO_DROP), np.nan, df[dcol])

    df = df.drop(columns=["agency_cd", "site_no", "tz_cd"] + flag_cols, errors="ignore")

    return df


# =========================================================
# 4. KEEP DISCHARGE ONLY
# =========================================================

def filter_discharge(df):
    qcols = [c for c in df.columns if "00060" in c]

    if not qcols:
        return None

    qcol = qcols[0]

    df = df[["datetime", qcol]].copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df[qcol] = pd.to_numeric(df[qcol], errors="coerce")

    return df.rename(columns={qcol: "discharge"})


# =========================================================
# 5. DAILY AGGREGATION + COMPLETENESS
# =========================================================

def aggregate_daily(df):
    df = df.set_index("datetime")

    expected = df.resample("D").count().mode().iloc[0]
    observed = df.resample("D").count()

    prop = observed / expected

    daily = df.resample("D").mean()
    daily = daily.where(prop > PROP_OBS_REQUIRED)

    return daily


# =========================================================
# PRMS LOAD + EXACT PIPELINE MATCH
# =========================================================

def load_prms():
    df = pd.read_csv(PRMS_FILE)

    # FIX: correct datetime column handling
    df["datetime"] = pd.to_datetime(df["date"])
    df = df.drop(columns=["date"])

    return df


def extract_prms(prms_df, site):
    seg = PRMS_SEGMENTS[site]

    df = prms_df[prms_df["seg_id_nat"] == seg].copy()

    # IMPORTANT: match original pipeline variable
    df = df.set_index("datetime")

    # CRITICAL: convert units (m3/s → cfs)
    df["seg_outflow"] = df["seg_outflow"] * 35.315

    return df["seg_outflow"].rename("prms_discharge")


def fill_gaps(usgs_daily, prms_series):
    df = usgs_daily.copy()

    # STRICT index alignment (NO join)
    df = df.join(prms_series, how="left")

    # EXACT rule: USGS overrides PRMS
    df["final_discharge"] = df["discharge"].fillna(df["prms_discharge"])

    return df


# =========================================================
# 7. PIPELINE PER SITE
# =========================================================

def process_site(site):
    print(f"Processing {site}")

    raw = fetch_usgs_iv(site)
    df = parse_rdb(raw)
    df = apply_flags(df)

    df = filter_discharge(df)
    if df is None:
        print(f"No discharge found for {site}")
        return

    daily = aggregate_daily(df)

    # -------------------------
    # PRMS GAP FILL STEP
    # -------------------------
    prms_df = load_prms()
    prms_series = extract_prms(prms_df, site)

    final_df = fill_gaps(daily, prms_series)

    # -------------------------
    # SAVE OUTPUT
    # -------------------------
    out = f"usgs_discharge_{site}_daily_final.csv"
    final_df.to_csv(out)

    print(f"Saved: {out}")


# =========================================================
# RUN ALL SITES
# =========================================================

def main():
    for site in SITES:
        process_site(site)


if __name__ == "__main__":
    main()