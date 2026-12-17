
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Network Intrusion Detector",
    layout="wide"
)

st.title("Network Intrusion Detection (UNSW-NB15)")
st.caption(
    "XGBoost binary classifier with a validation-tuned threshold. "
    "Demo on a benchmark dataset, not a production IDS."
)

CAT_COLS = ["proto", "service", "state"]


@st.cache_resource
def load_model():
    bundle = joblib.load("models/ids_model.joblib")
    return bundle["pipeline"], bundle["threshold"]


pipe, threshold = load_model()
expected = list(pipe.named_steps["prep"].feature_names_in_)

source = st.radio(
    "Input",
    ["Use sample flows", "Upload CSV"],
    horizontal=True
)

df = None

if source == "Use sample flows":
    df = pd.read_csv("sample_flows.csv")
else:
    up = st.file_uploader(
        "Upload a CSV of network flows",
        type="csv"
    )
    if up is not None:
        df = pd.read_csv(up)

if df is not None:
    df = df.drop(
        columns=["label", "attack_cat"],
        errors="ignore"
    )

    missing = [c for c in expected if c not in df.columns]

    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()

    X = df[expected].copy()
    X[CAT_COLS] = X[CAT_COLS].astype(str)

    proba = pipe.predict_proba(X)[:, 1]

    out = df.copy()
    out["attack_probability"] = proba.round(3)
    out["prediction"] = [
        "Attack" if p >= threshold else "Normal"
        for p in proba
    ]

    n_attack = int(
        (out["prediction"] == "Attack").sum()
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Flows analysed", len(out))
    c2.metric("Flagged as attack", n_attack)
    c3.metric("Decision threshold", f"{threshold:.3f}")

    st.bar_chart(out["prediction"].value_counts())

    show = out[
        ["prediction", "attack_probability"] + expected
    ]

    st.dataframe(
        show.style.apply(
            lambda r: [
                "background-color: #ffcccc"
                if r["prediction"] == "Attack"
                else ""
                for _ in r
            ],
            axis=1
        ),
        width="stretch",
        height=400
    )

else:
    st.info(
        "Choose the sample flows or upload a CSV "
        "to see predictions."
    )
