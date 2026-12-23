"""Run with: python -m streamlit run app.py"""
import io
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from lungct.common import CLASSES, MODELS

st.set_page_config(page_title="Explainable Lung CT", page_icon="🫁", layout="wide")
st.title("Explainable Lung CT Classification")
st.caption("A Comparative Study of CNN, ResNet18, and DenseNet121")
st.warning("Educational research only. Not a clinical diagnostic tool. Model scores are not a patient's probability of cancer.")
root = Path(st.sidebar.text_input("Artifacts folder", "artifacts"))
page = st.sidebar.radio("Page", ["Overview", "Dataset explorer", "Image prediction", "Model comparison", "Error analysis"])
available = [m for m in MODELS if (root / "models" / m / "best.pt").is_file()]


def missing(message):
    st.info(message)
    st.code('python -m lungct prepare --data-root "E:\\Projects\\Lung_CT_Classificiation\\Dataset"\npython -m lungct train --model all\npython -m lungct select\npython -m lungct evaluate --model all')


def display_prediction(name, image, heat_class):
    from lungct.explain import gradcam, overlay, predict
    from lungct.models import load_checkpoint
    # No global cache containing images; uploads stay in memory for the active session.
    model, checkpoint = load_checkpoint(root / "models" / name / "best.pt")
    size = checkpoint["config"]["image_size"]
    scores = predict(model, image, size)
    target = None if heat_class == "Predicted class" else CLASSES.index(heat_class)
    heat, target = gradcam(model, name, image, size, target)
    st.subheader(name)
    st.write("Predicted class:", CLASSES[int(scores.argmax())])
    st.caption(checkpoint.get("protocol", "Protocol unavailable"))
    st.bar_chart(pd.Series(scores, index=CLASSES, name="Model score"))
    a, b, c = st.columns(3)
    a.image(image, caption="Original")
    b.image(heat, caption=f"Grad-CAM: {CLASSES[target]}", clamp=True)
    c.image(overlay(image, heat), caption="Overlay")
    st.caption("Grad-CAM shows regions influencing the selected class score. It is not a verified tumor boundary and does not prove correctness. A blank map is possible.")


if page == "Overview":
    st.markdown("""This project compares a small CNN trained from scratch with ImageNet-pretrained ResNet18 and DenseNet121 on normal, benign, and malignant CT image labels.

The shared split manifest keeps verified patients and duplicate groups together. Without reliable patient metadata, experiments must be labeled exploratory and cannot establish performance on unseen patients.

Labels describe the source case. A slice from a malignant case may not visibly contain a tumor. Exported images lack the full CT study and may contain shortcuts such as text, borders, or acquisition artifacts.

Validation macro F1 selects checkpoints and the preferred model before final test evaluation. Displayed metrics are measured per deduplicated slice; confidence intervals use patient components when available.

This application accepts windowed 8-bit raster images, not raw DICOM or HU values. It does not provide staging, segmentation, or treatment recommendations.""")
    if not available:
        missing("No trained models are available yet. Prepare data and train to enable prediction.")
elif page == "Dataset explorer":
    audit_path = root / "data/audit.json"
    inventory_path = root / "data/inventory.csv"
    if not audit_path.exists() or not inventory_path.exists():
        missing("No dataset audit is available. Run preparation first.")
    else:
        audit = json.loads(audit_path.read_text())
        st.caption(audit["protocol"])
        st.bar_chart(pd.Series(audit["class_counts"], name="Image count"))
        st.metric("Readable images before deduplication", audit["readable_images"])
        st.write("Verified patient count:", audit["known_patients"] if audit["patient_ids_complete"] else "Unknown / incomplete")
        st.dataframe(pd.DataFrame(audit["dimensions"]), hide_index=True)
        frame = pd.read_csv(inventory_path, keep_default_na=False)
        label = st.selectbox("Class", CLASSES)
        sample = frame[frame["class"] == label]
        if len(sample):
            index = st.number_input("Sample index", 0, len(sample)-1, 0)
            from lungct.data import read_image
            try:
                st.image(read_image(sample.iloc[int(index)].path), width=350)
            except Exception as exc:
                st.error(f"Cannot open source image: {exc}")
        with st.expander("Full audit and count discrepancy"):
            st.json(audit)
elif page == "Image prediction":
    if not available:
        missing("No checkpoints available. Predictions will appear only after training.")
    else:
        st.info("A readable image is not automatically a suitable lung CT input. Uploaded images are kept in session memory, not written to disk.")
        upload = st.file_uploader("Windowed CT image (up to 20 MB)", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
        selected = st.multiselect("Compare trained models", available, default=available[:1])
        target = st.selectbox("Heatmap class", ["Predicted class"]+CLASSES)
        if upload is not None:
            try:
                if upload.size > 20*1024*1024:
                    raise ValueError("File exceeds 20 MB")
                from lungct.data import read_image
                image = read_image(io.BytesIO(upload.getvalue()))
                columns = st.columns(max(1, len(selected)))
                for column, name in zip(columns, selected):
                    with column:
                        display_prediction(name, image, target)
            except Exception as exc:
                st.error(f"Unable to process this image: {exc}")
elif page == "Model comparison":
    evaluated = [m for m in MODELS if (root / "evaluation" / m / "metrics.json").exists()]
    if not evaluated:
        missing("No final evaluation files. Lock the validation selection, then run evaluation.")
    else:
        if (root / "selection.json").exists():
            selection = json.loads((root / "selection.json").read_text())
            st.success(f"Preferred model selected on validation: {selection['preferred_model']}")
            st.caption(selection["rule"])
        rows = []
        for name in evaluated:
            result = json.loads((root / "evaluation" / name / "metrics.json").read_text())
            rows.append(dict(model=name, **{k: result[k] for k in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]},
                             inference_ms=result["latency"]["model_ms_median"], parameters=result["training"]["parameters"],
                             checkpoint_MB=result["training"]["checkpoint_bytes"]/1e6, training_seconds=result["training"]["training_seconds"]))
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        name = st.selectbox("Model details", evaluated)
        result = json.loads((root / "evaluation" / name / "metrics.json").read_text())
        st.caption(f"{result['metric_unit']} · {result['protocol']}")
        st.plotly_chart(px.imshow(result["confusion_matrix"], x=CLASSES, y=CLASSES, text_auto=True, labels={"x":"Predicted", "y":"True"}), use_container_width=True)
        history = pd.read_csv(root / "models" / name / "history.csv")
        st.plotly_chart(px.line(history, x="epoch", y=["train_macro_f1", "val_macro_f1"], title="Learning curves"), use_container_width=True)
        st.plotly_chart(px.line(history, x="epoch", y=["train_loss", "val_loss"], title="Loss"), use_container_width=True)
        st.dataframe(pd.DataFrame({k: result["per_class"][k] for k in CLASSES}).T)
        with st.expander("AUC, confidence intervals, and timing protocol"):
            st.json(result)
        import streamlit.components.v1 as components
        components.html((root / "evaluation" / name / "roc.html").read_text(encoding="utf-8"), height=500)
elif page == "Error analysis":
    evaluated = [m for m in available if (root / "evaluation" / m / "predictions.csv").exists()]
    if not evaluated:
        missing("Held-out predictions with ground-truth labels are required for error analysis.")
    else:
        name = st.selectbox("Model", evaluated)
        frame = pd.read_csv(root / "evaluation" / name / "predictions.csv", keep_default_na=False)
        truth = st.selectbox("True class", ["All"]+CLASSES)
        prediction = st.selectbox("Predicted class", ["All"]+CLASSES)
        correctness = st.selectbox("Outcome", ["All", "Incorrect", "Correct"])
        if truth != "All":
            frame = frame[frame["class"] == truth]
        if prediction != "All":
            frame = frame[frame.predicted == prediction]
        if correctness != "All":
            frame = frame[(frame["class"] == frame.predicted) == (correctness == "Correct")]
        st.write(f"{len(frame)} held-out slices match the filters")
        if len(frame):
            index = st.selectbox("Image", list(frame.index), format_func=lambda i: frame.loc[i, "relative_path"])
            row = frame.loc[index]
            st.write(f"True case label: {row['class']} · Predicted: {row.predicted}")
            target = st.selectbox("Heatmap class", ["Predicted class"]+CLASSES)
            try:
                from lungct.common import digest
                from lungct.data import read_image
                saved = json.loads((root / "evaluation" / name / "metrics.json").read_text())
                if digest(root / "models" / name / "best.pt") != saved["checkpoint_sha256"]:
                    raise ValueError("Checkpoint changed since evaluation")
                display_prediction(name, read_image(row.path), target)
            except Exception as exc:
                st.error(str(exc))
