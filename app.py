"""ReneWind - wind turbine failure prediction app (Streamlit)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import renewind_pipeline  # noqa: F401  (needed to load the saved pipeline)

HERE = Path(__file__).parent
st.set_page_config(page_title="ReneWind | Turbine Failure Prediction", page_icon="🌬️", layout="wide")


@st.cache_resource
def load_artifacts():
    cfg = json.loads((HERE / "config.json").read_text())
    # one sklearn Pipeline: SimpleImputer -> StandardScaler -> 5-network Keras ensemble
    pipeline = joblib.load(HERE / "renewind_pipeline.joblib")
    return cfg, pipeline


def predict_proba(df, cfg, pipeline):
    return pipeline.predict_proba(df[cfg["features"]].astype(float))[:, 1]


cfg, pipeline = load_artifacts()
FEATURES = cfg["features"]

st.title("🌬️ ReneWind: Wind Turbine Failure Prediction")
st.caption("التنبؤ بأعطال مولدات توربينات الرياح من قراءات 40 حساس")

with st.sidebar:
    st.header("Settings / الإعدادات")
    thr = st.slider("Alert threshold / عتبة الإنذار", 0.01, 0.99, float(cfg["threshold"]), 0.01,
                    help="Lower = catch more failures, more inspections. أقل = يمسك أعطال أكثر مع فحوصات أكثر")
    st.markdown(
        f"**Model:** {cfg['description']}\n\n"
        f"**Cross-validated:** recall {cfg['cv']['recall']:.0%}, precision {cfg['cv']['precision']:.0%}\n\n"
        f"**Test set:** recall {cfg['test']['recall']:.0%}, precision {cfg['test']['precision']:.0%}"
    )

tab_csv, tab_one = st.tabs(["📄 Upload CSV / رفع ملف", "✍️ One reading / قراءة واحدة"])

with tab_csv:
    st.write("Upload a CSV with columns **V1 … V40** (a `Target` column is optional, used to score the model).")
    sample = HERE / "sample.csv"
    if sample.exists():
        st.download_button("Download sample CSV / تحميل ملف تجريبي", sample.read_bytes(), "sample.csv", "text/csv")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing[:10])}{' …' if len(missing) > 10 else ''}")
        else:
            prob = predict_proba(df, cfg, pipeline)
            out = df.copy()
            out.insert(0, "failure_probability", prob.round(4))
            out.insert(1, "alert", np.where(prob >= thr, "⚠️ Inspect", "OK"))
            n_alert = int((prob >= thr).sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Turbines / توربينات", len(out))
            c2.metric("Alerts / إنذارات", n_alert)
            c3.metric("Alert rate", f"{n_alert / len(out):.1%}")
            if "Target" in df.columns:
                y = df["Target"].astype(int).values
                pred = (prob >= thr).astype(int)
                tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
                fp = int(((pred == 1) & (y == 0)).sum())
                st.subheader("Scored against Target")
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Failures caught", f"{tp}/{tp + fn}")
                d2.metric("Recall", f"{tp / max(tp + fn, 1):.1%}")
                d3.metric("Precision", f"{tp / max(tp + fp, 1):.1%}")
                d4.metric("False alarms", fp)
            st.dataframe(out.sort_values("failure_probability", ascending=False), use_container_width=True, height=420)
            st.download_button("Download predictions / تحميل النتائج", out.to_csv(index=False).encode(),
                               "renewind_predictions.csv", "text/csv")

with tab_one:
    st.write("Enter one set of sensor readings (blank = filled with the training median).")
    cols = st.columns(8)
    vals = {}
    for i, f in enumerate(FEATURES):
        vals[f] = cols[i % 8].number_input(f, value=None, format="%.4f", key=f)
    if st.button("Predict / تنبؤ", type="primary"):
        row = pd.DataFrame([{f: (np.nan if v is None else v) for f, v in vals.items()}])
        p = float(predict_proba(row, cfg, pipeline)[0])
        if p >= thr:
            st.error(f"⚠️ Likely failure: probability {p:.1%}. Schedule an inspection.")
        else:
            st.success(f"✅ No failure expected: probability {p:.1%}.")
