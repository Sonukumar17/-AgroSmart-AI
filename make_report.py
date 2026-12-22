"""Build the academic PDF report from saved metrics and actual app screenshots."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Project_Report.pdf"


def build():
    result_path = ROOT / "models" / "evaluation.json"
    if not result_path.exists():
        raise FileNotFoundError("Run python train_model.py before generating the report.")
    m = json.loads(result_path.read_text(encoding="utf-8"))
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=17*mm, bottomMargin=17*mm, title="AgroSmart AI Project Report")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="AgroTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=24, leading=29, alignment=1, textColor=colors.HexColor("#1f5a3d"), spaceAfter=8))
    styles.add(ParagraphStyle(name="AgroSub", parent=styles["Normal"], fontSize=11, leading=16,
        alignment=1, textColor=colors.HexColor("#496254"), spaceAfter=16))
    styles.add(ParagraphStyle(name="H2green", parent=styles["Heading2"], textColor=colors.HexColor("#1f5a3d"), spaceBefore=9, spaceAfter=5))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8.5, leading=12))
    story = [Spacer(1, 25*mm), Paragraph("AgroSmart AI", styles["AgroTitle"]),
             Paragraph("Smart Agriculture Intelligence System", styles["AgroSub"]),
             Paragraph("Academic Project Report", styles["AgroSub"]), Spacer(1, 8*mm),
             Paragraph("Problem statement", styles["H2green"]), Paragraph(
        "Farmers face uncertainty when matching crop choices to soil and environmental conditions. This project demonstrates a local machine learning application that analyzes published agricultural tables and provides crop rankings and a historical yield estimate.", styles["BodyText"]),
             Paragraph("Objectives", styles["H2green"]), Paragraph(
        "Build an accessible dashboard; summarize soil and weather measurements using dataset evidence; train a Random Forest crop classifier and yield regressor; evaluate both on held-out observations; and communicate limitations clearly.", styles["BodyText"]),
             Paragraph("Technology stack", styles["H2green"]), Paragraph(
        "Python 3, Streamlit, pandas, NumPy, scikit-learn, Plotly, Joblib and ReportLab. Models run locally without API keys or an external database.", styles["BodyText"]),
             Paragraph("Dataset description", styles["H2green"])]
    data = m["data"]
    rows = [["Dataset", "Records used", "Coverage / fields"],
            ["Crop recommendation", f"{data['recommendation_rows']:,}", f"{data['recommendation_crops']} crop labels; N, P, K, temperature, humidity, pH, rainfall"],
            ["Crop yield", f"{data['yield_rows']:,}", f"{data['yield_regions']} Indian regions; years {data['yield_year_range'][0]}-{data['yield_year_range'][1]}; state, district, crop, season, year, area, production"]]
    table = Table(rows, colWidths=[36*mm, 25*mm, 105*mm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1f5a3d")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#cbd8cc")),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("FONTSIZE",(0,0),(-1,-1),8),("LEADING",(0,0),(-1,-1),11),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f2f6f1")]),("PADDING",(0,0),(-1,-1),6)]))
    story += [table, Spacer(1,5), Paragraph(
        "Sources, field units, license caveats, and data limitations are recorded in data/README.md. Recommendation measurements are not universally calibrated thresholds. Yield is calculated as reported production divided by area; because source production units are not consistent or fully documented, output remains in source production units per hectare.", styles["Small"]),
        Paragraph("Machine learning methodology", styles["H2green"]), Paragraph(
        "Recommendation: median-imputation pipeline and Random Forest Classifier, stratified 80/20 train/test split, fixed seed 42. Yield: target = production / area; model inputs are state, district, year, season and crop. Area and production are excluded from model features to avoid target leakage. A grouped 80/20 split keeps State/District/Crop/Season series together; Random Forest Regressor is fitted on a seeded 60,000-row subset of real training records, and the deployable model on 80,000 real rows to keep local training practical. Metrics use the full held-out groups.", styles["BodyText"]),
        Paragraph("System architecture", styles["H2green"]), Paragraph(
        "CSV files -> cleaning and validation in train_model.py -> scikit-learn preprocessing -> held-out evaluation -> Joblib artifacts -> Streamlit forms and Plotly charts. No database or remote inference service is used.", styles["BodyText"]), PageBreak(),
        Paragraph("Model evaluation results", styles["H2green"])]
    c, y = m["recommendation"], m["yield"]
    perf = [["Classifier metric", "Measured value"], ["Accuracy", f"{c['accuracy']:.4f}"],
            ["Weighted precision", f"{c['precision_weighted']:.4f}"], ["Weighted recall", f"{c['recall_weighted']:.4f}"],
            ["Weighted F1", f"{c['f1_weighted']:.4f}"], ["Test observations", f"{c['test_rows']:,}"],
            ["Yield MAE (source units/ha)", f"{y['mae']:.4f}"], ["Yield RMSE (source units/ha)", f"{y['rmse']:.4f}"],
            ["Yield R-squared", f"{y['r2']:.4f}"], ["Yield test observations", f"{y['test_rows']:,}"]]
    t = Table(perf, colWidths=[75*mm,45*mm])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1f5a3d")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#cbd8cc")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f2f6f1")]),("PADDING",(0,0),(-1,-1),6)]))
    recommendation_top = sorted(m["feature_importance"]["recommendation"].items(), key=lambda x:x[1], reverse=True)[:3]
    yield_top = sorted(m["feature_importance"]["yield"].items(), key=lambda x:x[1], reverse=True)[:3]
    fi = [["Model", "Leading features (impurity importance)"]]
    fi += [["Recommendation", ", ".join(f"{name} {value:.3f}" for name,value in recommendation_top)],
           ["Yield", ", ".join(f"{name.replace('cat__','').replace('num__','')} {value:.3f}" for name,value in yield_top)]]
    ft = Table(fi, colWidths=[35*mm,115*mm])
    ft.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1f5a3d")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#cbd8cc")),("PADDING",(0,0),(-1,-1),6),
        ("FONTSIZE",(0,0),(-1,-1),8)]))
    misses = sum(sum(row) for row in c["confusion_matrix"]) - sum(c["confusion_matrix"][i][i] for i in range(len(c["confusion_matrix"])))
    story += [t, Spacer(1,7), Paragraph("Leading model features", styles["H2green"]), ft, Spacer(1,5), Paragraph(
        f"The classifier correctly labeled {c['test_rows']-misses:,} of {c['test_rows']:,} test rows ({misses} errors). Yield MAE was {y['mae']:.2f} and RMSE {y['rmse']:.2f} source units/ha; the large gap reflects a strongly skewed target. These values and impurity-based feature ranks describe the specified data and splits only, do not establish causation, and do not guarantee future or field performance. Crop scores are not success probabilities.", styles["Small"]), PageBreak(),
        Paragraph("Actual working application screenshots", styles["H2green"])]
    screenshots = [("Dashboard", ROOT/"screenshots"/"dashboard.png"),
                   ("Crop recommendation", ROOT/"screenshots"/"recommendation.png"),
                   ("Yield prediction", ROOT/"screenshots"/"yield_prediction.png")]
    present = [(label, path) for label, path in screenshots if path.exists()]
    if present:
        for index, (label, path) in enumerate(present):
            if label == "Yield prediction" and index > 0:
                story.append(PageBreak())
            story += [Paragraph(label, styles["Heading3"]),
                      Image(str(path), width=150*mm, height=112.5*mm, kind="proportional"), Spacer(1,2)]
    else:
        story.append(Paragraph("No application screenshots were present. Capture the Dashboard with dataset cards and chart; Crop Recommendation after submitting values and showing ranked output; and Yield Prediction after submitting valid region, crop, season and year inputs. Save these as screenshots/dashboard.png, screenshots/recommendation.png, and screenshots/yield_prediction.png, then run python make_report.py.", styles["BodyText"]))
    story += [Paragraph("Conclusion", styles["H2green"]), Paragraph(
        "AgroSmart AI combines a soil-and-climate crop ranking demo with a region-aware historical yield estimate in a responsive local dashboard. The pipeline is reproducible and saves evaluated models for use by the app. Dataset provenance and unit limitations are surfaced in the interface and project documentation.", styles["BodyText"]),
        Paragraph("Future scope", styles["H2green"]), Paragraph(
        "Future work could use locally validated soil tests and weather observations, clearer crop-specific production units, more recent official yield tables, temporally separated evaluation, probability calibration, and farmer or extension feedback. Such additions should be sourced and validated before making stronger recommendations.", styles["BodyText"]),
        Paragraph("References and data notes", styles["H2green"]), Paragraph(
        "Crop recommendation data commonly mirrored at Kaggle: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset. Historical Indian crop production mirror: https://www.kaggle.com/datasets/abhinand05/crop-production-in-india. OGD India catalog: https://data.gov.in/catalog/agriculture-production-stock-yield. License terms can differ by individual resource; consult data/README.md and upstream terms before redistribution.", styles["Small"]),
        Spacer(1,8), Paragraph("AgroSmart AI | educational project | generated from measured model results", styles["Small"])]

    def footer(canvas, report_doc):
        canvas.saveState()
        canvas.setFont("Helvetica",8)
        canvas.setFillColor(colors.HexColor("#65806c"))
        canvas.drawString(18*mm,10*mm,"AgroSmart AI | Academic project report")
        canvas.drawRightString(192*mm,10*mm,f"Page {report_doc.page}")
        canvas.restoreState()

    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(f"Created {OUT}")


if __name__ == "__main__":
    build()
