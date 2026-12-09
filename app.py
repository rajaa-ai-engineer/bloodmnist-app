"""
app.py - واجهة Streamlit: تنبؤ بصورة + عرض نتايج التدريب والتقييم.

التشغيل محلياً:  streamlit run app.py
MODEL_ID = مسار فولدر محلي (bloodmnist_vit) أو اسم ريبو على Hugging Face (user/bloodmnist-vit)
"""
import json
import os

import streamlit as st
import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

MODEL_ID = os.environ.get("MODEL_ID", "bloodmnist_vit")

st.set_page_config(page_title="BloodMNIST ViT", layout="wide")


def get_file(name):
    """يرجّع مسار ملف (من فولدر محلي أو من Hugging Face Hub)."""
    if os.path.isdir(MODEL_ID):
        path = os.path.join(MODEL_ID, name)
        return path if os.path.exists(path) else None
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(MODEL_ID, name)
    except Exception:
        return None


@st.cache_resource
def load_model():
    processor = ViTImageProcessor.from_pretrained(MODEL_ID)
    model = ViTForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model


st.title("🩸 Classify_BloodCells - ViT على BloodMNIST")
st.caption("Educational_project.")

tab_pred, tab_metrics = st.tabs(["predection", "Testing_evaluation"])

with tab_pred:
    processor, model = load_model()
    files = st.file_uploader(
        "upload one image or more",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
    if files:
        rows, images = [], []
        for file in files:
            image = Image.open(file).convert("RGB")
            with torch.no_grad():
                inputs = processor(image, return_tensors="pt")
                probs = model(**inputs).logits.softmax(-1)[0]
            top = int(probs.argmax())
            label = model.config.id2label[top]
            images.append((image, f"{label} ({probs[top]:.0%})"))
            rows.append(
                {"الملف": file.name, "التنبؤ": label, "الثقة": f"{probs[top]:.1%}"}
            )

        st.subheader(f"النتايج ({len(files)} صورة)")
        st.dataframe(rows, use_container_width=True)

        cols = st.columns(4)
        for i, (img, caption) in enumerate(images):
            cols[i % 4].image(img, caption=caption, use_container_width=True)

        if len(files) == 1:
            st.bar_chart(
                {model.config.id2label[i]: float(probs[i]) for i in range(len(probs))}
            )

with tab_metrics:
    path = get_file("metrics.json")
    if not path:
        st.warning("ملف metrics.json مش موجود. شغّل train.py الأول.")
    else:
        with open(path) as f:
            m = json.load(f)
        c1, c2, c3 = st.columns(3)
        c1.metric("Test Accuracy", f"{m['test']['accuracy']:.2%}")
        c2.metric("Test Macro-F1", f"{m['test']['f1_macro']:.2%}")
        c3.metric("Val Accuracy", f"{m['validation'].get('accuracy', 0):.2%}")

        st.subheader("AUC for each cell type")
        st.table({k: [f"{v:.4f}"] for k, v in m["auc_per_class"].items()})

        st.subheader("Classification report")
        rep = {k: v for k, v in m["classification_report"].items() if isinstance(v, dict)}
        st.dataframe(rep)

        a, b = st.columns(2)
        cm_path, roc_path = get_file("confusion_matrix.png"), get_file("roc_curve.png")
        if cm_path:
            a.image(cm_path, caption="Confusion matrix")
        if roc_path:
            b.image(roc_path, caption="ROC curves")
