"""Front end: talks to the price API over HTTP and reads monitoring reports.

Run:  API_URL=http://localhost:8000 streamlit run app/streamlit_app.py
"""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
ART = Path(os.environ.get("DUBAI_ARTIFACTS", Path(__file__).resolve().parents[1] / "artifacts"))

st.set_page_config(page_title="Dubai home price — MLOps demo", layout="wide")
st.title("What is a Dubai home worth?")


@st.cache_data(ttl=60)
def get(path):
    r = requests.get(f"{API}{path}", timeout=10)
    r.raise_for_status()
    return r.json()


try:
    model = get("/model")
except Exception as e:  # API down: say so plainly
    st.error(f"The price API at {API} is not reachable ({e}). Start it with `docker compose up api`.")
    st.stop()

st.caption(f"Model {model['version']} · market history as of {model['history_as_of']} · "
           f"trained on {model['trained_on']['rows']:,} DLD sales up to "
           f"{model['trained_on']['to']} · median error on its last 30 days before cutoff: "
           f"{model['holdout']['model']['mdape_pct']:.2f}% (building rule: "
           f"{model['holdout']['building_rule']['mdape_pct']:.2f}%)")

tab1, tab2, tab3 = st.tabs(["Price a home", "Monitoring", "2025-26 replay"])

with tab1:
    areas = get("/areas")
    names = [a["area"] for a in areas]
    c1, c2, c3 = st.columns(3)
    area = c1.selectbox("Area (DLD name)", names)
    ptype = c2.selectbox("Type", ["Unit", "Villa"])
    reg = c3.selectbox("Off-plan / Ready", ["Ready", "Off-Plan"])
    c4, c5, c6, c7 = st.columns(4)
    size = c4.number_input("Size (m²)", 20.0, 2000.0, 75.0 if ptype == "Unit" else 250.0, step=5.0)
    rooms = c5.selectbox("Bedrooms", [0, 1, 2, 3, 4, 5], index=1,
                         format_func=lambda r: "Studio" if r == 0 else ("5+" if r == 5 else str(r)))
    parking = c6.checkbox("Parking included", True)
    proc = c7.selectbox("DLD procedure", ["Sell", "Delayed", "Development", "LeaseToOwn", "PaymentPlan", "Other"])
    projects = ["(not specified)"] + [p["project"] for p in get(f"/areas/{area}/projects")]
    proj = st.selectbox("Project (optional — uses the project's own sales history)", projects)
    body = {"area": area, "property_type": ptype, "reg_type": reg, "area_sqm": size, "rooms": rooms,
            "has_parking": parking, "procedure": proc,
            "project_name": None if proj.startswith("(") else proj}
    r = requests.post(f"{API}/predict", json=body, timeout=10)
    if r.ok:
        p = r.json()
        k = st.columns(3)
        k[0].metric("Estimated price", f"AED {p['price_aed']:,.0f}")
        k[1].metric("Per m²", f"AED {p['price_per_sqm_aed']:,.0f}")
        k[2].metric("80% range", f"AED {p['interval_80'][0]:,.0f} – {p['interval_80'][1]:,.0f}")
        st.write("Evidence the model used:", p["evidence"])
        for w in p["warnings"]:
            st.warning(w)
        with st.expander("Request sent to the API"):
            st.code(json.dumps(body, indent=1), language="json")
    else:
        st.error(r.text)

with tab2:
    reps = sorted((ART / "reports").glob("monitor_*.json"))
    if not reps:
        st.info("No monitoring reports yet. Run `docker compose run --rm pipeline monitor`.")
    else:
        rows = [json.loads(p.read_text()) for p in reps]
        df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("psi", "reasons")} for r in rows])
        st.dataframe(df, width="stretch")
        last = rows[-1]
        st.subheader(f"Drift in {last['month']} vs the model's last training year (PSI)")
        st.bar_chart(pd.Series(last["psi"]).sort_values())
        st.caption("PSI below 0.10: stable · 0.10–0.25: watch · above 0.25: large shift. "
                   "Prices enter as ratios to the market (area_vs_market, segment_vs_market), so a "
                   "market-wide rise is not counted as drift. Retraining follows the schedule and the gate, "
                   "not this chart.")
    inp = ART / "reports" / "inputs.json"
    if inp.exists():
        st.subheader("What the API has been asked (prediction log)")
        st.json(json.loads(inp.read_text()))
    reg = ART / "registry.json"
    if reg.exists():
        st.subheader("Model registry history")
        st.dataframe(pd.DataFrame(json.loads(reg.read_text())["history"]), width="stretch")

with tab3:
    sf = ART / "simulation" / "state.json"
    if not sf.exists():
        st.info("Run `docker compose run --rm pipeline simulate` to replay 2025-26.")
    else:
        s = json.loads(sf.read_text())
        m = pd.DataFrame(s["months"])
        fig = go.Figure()
        for col, name in [("frozen_no_refresh", "Trained once, history never refreshed"),
                          ("frozen", "Trained once, history refreshed daily"),
                          ("triggered", "Retrain when the monitor asks"),
                          ("monthly", "Retrain monthly, history refreshed daily"),
                          ("building_rule", "Building rule (baseline)")]:
            fig.add_scatter(x=m["month"], y=m[col], mode="lines+markers", name=name)
        fig.update_layout(yaxis_title="Median absolute % error", height=420)
        st.plotly_chart(fig, width="stretch")
        if "summary" in s:
            st.json(s["summary"])
