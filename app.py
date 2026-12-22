"""AgroSmart AI: local Streamlit application for crop decision support."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train_model import load_recommendation_data, load_yield_data, validate_recommendation_input

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
GREEN = "#1f5a3d"

st.set_page_config(page_title="AgroSmart AI | Smart Agriculture", page_icon="\U0001F331", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
:root { --forest:#1f5a3d; --leaf:#3b8050; --cream:#f7f5eb; --ink:#1e3027; }
.stApp { background:linear-gradient(180deg,#faf9f3 0%,#f5f7f1 100%); color:var(--ink); font-family:'Segoe UI',Arial,sans-serif; }
.stApp p { color:#26382e; font-size:1.02rem; line-height:1.58; }
.stApp [data-testid="stCaptionContainer"] { color:#405647 !important; font-size:.91rem; line-height:1.45; }
h1,h2,h3 { font-family:'Segoe UI',Arial,sans-serif !important; color:var(--forest); }
[data-testid="stMetricLabel"] { color:#32483a !important; font-size:.96rem; }
[data-testid="stMetricValue"] { color:#1e3027 !important; font-weight:700; }
[data-testid="stMetric"] {background:#fff;border:1px solid #e1e9df;padding:18px 20px;border-radius:18px;box-shadow:0 4px 16px #24452a0b;}
div[data-testid="stForm"] {background:#fff;border:1px solid #e1e9df;padding:20px;border-radius:18px;}
.hero {background:linear-gradient(120deg,#17452e,#34734a);color:#fff;padding:30px 34px;border-radius:22px;margin:4px 0 20px;}
.hero h1 {color:white!important;margin:0;font-size:2.1rem}.hero p {color:#e5f1e7;margin:8px 0 0;font-size:1.03rem}
.note {background:#fff8df;border-left:4px solid #d5a32a;border-radius:8px;padding:12px 16px;color:#56451b;margin:12px 0}
.good {background:#eaf4eb;border-left:4px solid #42845a;border-radius:8px;padding:12px 16px;color:#21482e;margin:12px 0}
section[data-testid="stSidebar"] {background:#edf2e9}
.stButton>button,.stFormSubmitButton>button {background:#1f5a3d;color:#fff;border:1px solid #1f5a3d;border-radius:10px;font-weight:700}
.stButton>button:hover,.stFormSubmitButton>button:hover {background:#17452e;color:#fff;border-color:#17452e}
@media(max-width:700px){.hero{padding:22px}.hero h1{font-size:1.6rem}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    rec_path, yield_path = MODEL_DIR / "crop_recommender.joblib", MODEL_DIR / "yield_predictor.joblib"
    if not rec_path.exists() or not yield_path.exists():
        raise FileNotFoundError("Models are not trained. Run `python train_model.py` from the project folder.")
    return joblib.load(rec_path), joblib.load(yield_path)


@st.cache_data
def get_data():
    return load_recommendation_data(), load_yield_data()


try:
    rec_art, yield_art = load_models()
    rec_data, yield_data = get_data()
except Exception as exc:
    st.error(f"AgroSmart could not load its local data or models: {exc}")
    st.info("Install packages with `python -m pip install -r requirements.txt`, then run `python train_model.py`.")
    st.stop()

with st.sidebar:
    st.markdown("## AgroSmart AI")
    st.caption("Smart Agriculture Intelligence")
    page = st.radio("Navigation", ["Dashboard", "Soil & Environment", "Crop Recommendation",
        "Yield Prediction", "Crop Comparison", "Model Performance"], label_visibility="collapsed")
    st.divider()
    st.caption("Local models | no API keys | historical evidence")

st.markdown('<div class="hero"><h1>&#127793; AgroSmart AI</h1><p>Practical crop insights, grounded in agricultural datasets.</p></div>', unsafe_allow_html=True)

if page == "Dashboard":
    st.subheader("Your agriculture intelligence dashboard")
    st.write("Explore soil and weather measurements, compare suitable crop classes, and examine historical yield patterns. The results are decision support, not a guarantee of field performance.")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Crop classes", f"{rec_data.label.nunique()}", "recommendation dataset")
    d2.metric("Recommendation records", f"{len(rec_data):,}")
    d3.metric("Yield records", f"{len(yield_data):,}", "after quality filtering")
    d4.metric("Yield regions", f"{yield_data.State_Name.nunique()}", "states / territories")
    left, right = st.columns([1.1, .9])
    with left:
        st.markdown("### Crop label coverage")
        counts = rec_data.label.value_counts().rename_axis("Crop").reset_index(name="Records")
        st.plotly_chart(px.bar(counts, x="Crop", y="Records", color_discrete_sequence=[GREEN]).update_layout(height=390, xaxis_tickangle=-40, margin=dict(l=10,r=10,t=10,b=10)), width="stretch")
    with right:
        st.markdown("### Yield data at a glance")
        st.metric("Observed years", f"{int(yield_data.Crop_Year.min())} to {int(yield_data.Crop_Year.max())}")
        st.metric("Crop types", str(yield_data.Crop.nunique()))
        st.metric("Valid region-crop-season series", f"{yield_data.groupby(['State_Name', 'District_Name', 'Crop', 'Season']).ngroups:,}")
        st.markdown('<div class="note">Production units vary across crops in the source. Estimates retain the source unit per hectare and should be interpreted within a crop.</div>', unsafe_allow_html=True)
    st.markdown("### Start here")
    st.write("Use **Soil & Environment** to see how your measurements sit within the recommendation dataset. Open **Crop Recommendation** for the top three Random Forest rankings, or **Yield Prediction** for a historical, region-aware estimate.")

elif page == "Soil & Environment":
    st.subheader("Soil health and environmental context")
    st.write("Enter measurements in the units shown. Context bands below come from this dataset's observed quartiles; they are descriptive, not agronomic thresholds.")
    feat_labels = [("N","Nitrogen (N)","source units (not documented)"),("P","Phosphorus (P)","source units (not documented)"),("K","Potassium (K)","source units (not documented)"),("ph","Soil pH","pH"),("temperature","Temperature","deg C"),("humidity","Humidity","%"),("rainfall","Rainfall","mm")]
    cols=st.columns(4)
    for i,(key,label,unit) in enumerate(feat_labels):
        q=rec_data[key].quantile([.25,.5,.75]).tolist()
        with cols[i%4]:
            st.markdown(f"**{label}**")
            st.caption(unit)
            st.caption(f"Observed Q1 / median / Q3: {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f}")
    st.markdown('<div class="note">N, P, and K units and source measurement methods are not fully documented in the commonly distributed recommendation table. Use a local soil test and extension guidance for management decisions.</div>', unsafe_allow_html=True)
    st.markdown("### Put a sample in context")
    context = {}
    labels = {"N":"Nitrogen (N)","P":"Phosphorus (P)","K":"Potassium (K)","ph":"Soil pH",
              "temperature":"Temperature (deg C)","humidity":"Humidity (%)","rainfall":"Rainfall (mm)"}
    with st.form("soil_context_form"):
        context_cols = st.columns(4)
        for i, key in enumerate(rec_art["features"]):
            low, high = rec_art["ranges"][key]
            with context_cols[i % 4]:
                context[key] = st.number_input(labels[key], min_value=float(low), max_value=float(high),
                    value=float(rec_data[key].median()), step=0.1 if key not in ["N","P","K"] else 1.0,
                    key=f"context_{key}")
        context_submitted = st.form_submit_button("Analyze dataset context", type="primary", width="stretch")
    if context_submitted:
        try:
            context = validate_recommendation_input(context, rec_art["ranges"])
            rows=[]
            for key, value in context.items():
                series=rec_data[key]
                percentile=float((series <= value).mean() * 100)
                band="lower quarter" if percentile < 25 else "upper quarter" if percentile >= 75 else "middle half"
                rows.append({"Measurement":labels[key],"Input":value,"Dataset median":series.median(),
                             "Observed percentile":percentile,"Dataset context":band})
            st.dataframe(pd.DataFrame(rows).style.format({"Input":"{:.2f}","Dataset median":"{:.2f}","Observed percentile":"{:.0f}%"}),hide_index=True,width="stretch")
            st.caption("Quartile language describes this sample only. It does not mark a crop-specific deficiency, optimal level, or universal threshold.")
        except ValueError as exc:
            st.error(str(exc))
    st.markdown("### Dataset distributions")
    numeric=rec_data[rec_art["features"]].melt(var_name="Measurement",value_name="Value")
    st.plotly_chart(px.box(numeric,x="Measurement",y="Value",color="Measurement",points=False).update_layout(showlegend=False,height=390),width="stretch")

elif page == "Crop Recommendation":
    st.subheader("Find crops with similar recorded conditions")
    st.write("The Random Forest ranks crops using soil nutrients and environmental inputs. Scores are relative model vote shares used for ranking, not calibrated probabilities or success chances.")
    input_values={}
    with st.form("recommendation_form"):
        c1,c2,c3=st.columns(3)
        config=[("N","Nitrogen (N)",c1),("P","Phosphorus (P)",c1),("K","Potassium (K)",c1),("ph","Soil pH",c2),("temperature","Temperature (deg C)",c2),("humidity","Humidity (%)",c2),("rainfall","Rainfall (mm)",c3)]
        for key,label,col in config:
            lo,hi=rec_art["ranges"][key]
            with col: input_values[key]=st.number_input(label,min_value=float(lo),max_value=float(hi),value=float(rec_data[key].median()),step=0.1 if key not in ["N","P","K"] else 1.0,help=f"Training data range: {lo:.2f} to {hi:.2f}")
        submitted=st.form_submit_button("Recommend top three",type="primary",width="stretch")
    if submitted:
        try:
            input_values = validate_recommendation_input(input_values, rec_art["ranges"] )
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        row=pd.DataFrame([input_values],columns=rec_art["features"] )
        model=rec_art["model"]
        ranking=model.predict_proba(row)[0]
        order=np.argsort(ranking)[::-1][:3]
        names=model.named_steps["model"].classes_[order]
        st.session_state["recommended_crops"] = names.tolist()
        out=pd.DataFrame({"Crop":names,"Model ranking score (%)":ranking[order]*100})
        st.markdown("### Top three model rankings")
        for i,(_,r) in enumerate(out.iterrows(),1):
            st.markdown(f'<div class="good"><b>#{i} {r["Crop"]}</b> &nbsp; relative model score {r["Model ranking score (%)"]:.1f}%</div>',unsafe_allow_html=True)
        st.plotly_chart(px.bar(out.sort_values("Model ranking score (%)"),x="Model ranking score (%)",y="Crop",orientation="h",text_auto=".1f",color_discrete_sequence=[GREEN]).update_layout(height=250,margin=dict(l=10,r=20,t=15,b=10)),width="stretch")
        st.caption("Scores describe how the fitted forest distributes votes across its crop classes for this input. They do not mean a matching percentage of crops will succeed.")
        st.markdown("### Where your values sit in the dataset")
        rows=[]
        for key in rec_art["features"]:
            s=rec_data[key]; value=input_values[key]
            rows.append({"Measurement":key,"Your input":value,"Dataset median":s.median(),"Observed range":f"{s.min():.2f} to {s.max():.2f}","Dataset percentile":float((s<=value).mean()*100)})
        st.dataframe(pd.DataFrame(rows).style.format({"Your input":"{:.2f}","Dataset median":"{:.2f}","Dataset percentile":"{:.0f}%"}),hide_index=True,width="stretch")
        st.info("Compare candidates with local soil tests, water availability, season, market access, and advice from agricultural extension staff.")

elif page == "Yield Prediction":
    st.subheader("Estimate historical crop yield")
    st.write("This Random Forest Regressor learns from district, state, crop, season, and year records. Yield is reported production divided by recorded area.")
    st.markdown(f'<div class="note">Unit: <b>{yield_art["unit"]}</b>. This is the source production unit per hectare; the underlying source does not document a consistent unit across crops. Historical records span {yield_art["year_range"][0]} to {yield_art["year_range"][1]}.</div>',unsafe_allow_html=True)
    with st.form("yield_form"):
        a,b,c=st.columns(3)
        states=yield_art["options"]["State_Name"]
        state=a.selectbox("State / region",states)
        districts=sorted(yield_data.loc[yield_data.State_Name==state,"District_Name"].unique().tolist())
        district=b.selectbox("District",districts)
        crops=sorted(yield_data.loc[(yield_data.State_Name==state)&(yield_data.District_Name==district),"Crop"].unique().tolist())
        crop=c.selectbox("Crop",crops)
        seasons=sorted(yield_data.loc[(yield_data.State_Name==state)&(yield_data.District_Name==district)&(yield_data.Crop==crop),"Season"].unique().tolist())
        season=a.selectbox("Season",seasons)
        year=b.number_input("Crop year",min_value=yield_art["year_range"][0],max_value=yield_art["year_range"][1],value=yield_art["year_range"][1],step=1)
        submitted=st.form_submit_button("Estimate yield",type="primary",width="stretch")
    if submitted:
        row=pd.DataFrame([{"State_Name":state,"District_Name":district,"Crop_Year":int(year),"Season":season,"Crop":crop}],columns=yield_art["features"])
        prediction=max(0,float(yield_art["model"].predict(row)[0]))
        hist=yield_data[(yield_data.State_Name==state)&(yield_data.District_Name==district)&(yield_data.Crop==crop)&(yield_data.Season==season)]
        st.metric("Estimated yield",f"{prediction:.2f} {yield_art['unit']}")
        if len(hist):
            st.caption(f"Selected series has {len(hist)} valid historical records; observed median {hist.Yield_per_ha.median():.2f}, range {hist.Yield_per_ha.min():.2f} to {hist.Yield_per_ha.max():.2f} source units/ha.")
            chart=hist.groupby("Crop_Year",as_index=False).Yield_per_ha.median()
            fig=px.line(chart,x="Crop_Year",y="Yield_per_ha",markers=True,labels={"Yield_per_ha":"Observed yield (source units/ha)"},color_discrete_sequence=[GREEN])
            fig.add_scatter(x=[int(year)],y=[prediction],mode="markers",name="Model estimate",marker=dict(size=13,color="#d29425"))
            st.plotly_chart(fig,width="stretch")
        st.info("This is a historical-pattern estimate, not a guaranteed outcome. Weather, soil tests, seed, irrigation, pest pressure, and management are not represented by this yield dataset.")

elif page == "Crop Comparison":
    st.subheader("Compare crops represented by the recommendation data")
    st.write("Comparison uses the same input as the recommendation form, and describes each crop's recorded feature profile. Observations are not field-specific prescriptions.")
    default_crops=st.session_state.get("recommended_crops",sorted(rec_data.label.unique())[:3])
    selected=st.multiselect("Crops to compare",sorted(rec_data.label.unique()),default=default_crops,max_selections=8)
    features=st.multiselect("Measurements",rec_art["features"],default=["N","P","K","rainfall"])
    if selected and features:
        profile=rec_data[rec_data.label.isin(selected)].groupby("label")[features].median().reset_index().melt(id_vars="label",var_name="Measurement",value_name="Observed median")
        st.plotly_chart(px.bar(profile,x="Measurement",y="Observed median",color="label",barmode="group",color_discrete_sequence=px.colors.qualitative.Safe).update_layout(height=430),width="stretch")
        summary=rec_data[rec_data.label.isin(selected)].groupby("label")[features].agg(["median","min","max"])
        st.dataframe(summary.round(2),width="stretch")
        st.caption("These summary values reflect only the bundled recommendation dataset's sample distribution. They do not establish universal nutrient requirements.")
    else: st.warning("Select at least one crop and one measurement to compare.")

else:
    st.subheader("Model performance on held-out data")
    st.write("Metrics below were computed by `train_model.py` using the bundled data and fixed seed 42. Performance summarizes these splits and does not guarantee future or field performance.")
    cm=rec_art["metrics"]; ym=yield_art["metrics"]
    st.markdown("### Crop recommendation classifier")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Accuracy",f"{cm['accuracy']:.3f}");c2.metric("Weighted precision",f"{cm['precision_weighted']:.3f}");c3.metric("Weighted recall",f"{cm['recall_weighted']:.3f}");c4.metric("Weighted F1",f"{cm['f1_weighted']:.3f}")
    st.caption(f"Test rows: {cm['test_rows']:,}  stratified random split  fixed seed 42")
    labels=cm["labels"]
    fig=px.imshow(np.array(cm["confusion_matrix"]),x=labels,y=labels,color_continuous_scale="Greens",labels={"x":"Predicted crop","y":"Actual crop","color":"Records"},aspect="auto")
    fig.update_layout(height=650,margin=dict(l=10,r=10,t=20,b=10),xaxis_tickangle=-45)
    st.plotly_chart(fig,width="stretch")
    st.markdown("### Yield regressor")
    c1,c2,c3=st.columns(3);c1.metric("MAE",f"{ym['mae']:.3f} source units/ha");c2.metric("RMSE",f"{ym['rmse']:.3f} source units/ha");c3.metric("R-squared",f"{ym['r2']:.3f}")
    st.caption(f"Test rows: {ym['test_rows']:,}  {ym['split']}")
    st.markdown("### Random Forest feature importance")
    left,right=st.columns(2)
    for col,title,key in [(left,"Recommendation features","recommendation"),(right,"Yield categorical/numeric inputs","yield")]:
        importance=rec_art["metrics"].get("feature_importance") if False else None
        vals=joblib.load(MODEL_DIR / ("crop_recommender.joblib" if key=="recommendation" else "yield_predictor.joblib"))
        if key=="recommendation": pairs=list(zip(vals["features"],vals["model"].named_steps["model"].feature_importances_))
        else:
            names=vals["model"].named_steps["preprocess"].get_feature_names_out(); imps=vals["model"].named_steps["model"].feature_importances_
            pairs=sorted(zip(names,imps),key=lambda x:x[1],reverse=True)[:15]
        dat=pd.DataFrame(pairs,columns=["Feature","Importance"]).sort_values("Importance")
        with col:
            st.plotly_chart(px.bar(dat,x="Importance",y="Feature",orientation="h",color_discrete_sequence=[GREEN]).update_layout(height=max(300,22*len(dat)),margin=dict(l=5,r=5,t=15,b=5)),width="stretch")
    st.caption("Impurity-based importance describes how trees used inputs during training. It is not causal evidence and can favor high-cardinality categories.")

st.divider()
st.caption("AgroSmart AI  Educational decision support  Verify plans with local agronomic expertise")


