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


st.title("🩸 تصنيف خلايا الدم - ViT على BloodMNIST")
st.caption("مشروع تعليمي، مش أداة تشخيص طبي.")

tab_pred, tab_metrics = st.tabs(["التنبؤ", "نتايج الموديل"])

with tab_pred:
    processor, model = load_model()
    file = st.file_uploader("ارفع صورة خلية دم", type=["png", "jpg", "jpeg"])
    if file:
        image = Image.open(file).convert("RGB")
        left, right = st.columns(2)
        left.image(image, caption="الصورة", width=250)
        with torch.no_grad():
            inputs = processor(image, return_tensors="pt")
            probs = model(**inputs).logits.softmax(-1)[0]
        top = probs.argsort(descending=True)[:3]
        right.subheader(model.config.id2label[int(top[0])])
        right.write(f"الثقة: {probs[top[0]]:.1%}")
        right.bar_chart(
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

        st.subheader("AUC لكل كلاس")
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
