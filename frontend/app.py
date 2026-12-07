"""Streamlit dashboard for the DermaVision AI educational prototype."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gradcam import explain_image
from src.explanation import analyze_visual_image, build_prediction_explanation
from src.predict import DEFAULT_CHECKPOINT, ModelBundle, predict_image, prepare_image, load_model_bundle
from src.preprocess import load_rgb_image

CLASS_INFO = {
    "akiec": (
        "Actinic keratoses / intraepithelial carcinoma",
        "A keratinocyte-related lesion category in the HAM10000 dataset.",
    ),
    "bcc": (
        "Basal cell carcinoma",
        "A keratinocyte-related lesion category in the HAM10000 dataset.",
    ),
    "bkl": (
        "Benign keratosis-like lesions",
        "A group of keratosis-like lesion examples in the HAM10000 dataset.",
    ),
    "df": (
        "Dermatofibroma",
        "A fibrous skin-lesion category represented in the HAM10000 dataset.",
    ),
    "mel": (
        "Melanoma",
        "A melanocytic lesion category represented in the HAM10000 dataset.",
    ),
    "nv": (
        "Melanocytic nevi",
        "Mole-like melanocytic lesion examples in the HAM10000 dataset.",
    ),
    "vasc": (
        "Vascular lesions",
        "Blood-vessel-related lesion examples in the HAM10000 dataset.",
    ),
}


@st.cache_resource(show_spinner="Loading the trained model…")
def get_model() -> ModelBundle:
    """Cache the actual trained model for this Streamlit process."""
    return load_model_bundle(DEFAULT_CHECKPOINT)


def main() -> None:
    st.set_page_config(page_title="DermaVision AI", page_icon="🔬", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {max-width: 1180px; padding-top: 2rem;}
         .hero {padding: 1.4rem 1.6rem; border-radius: 18px;
               background: linear-gradient(120deg, #12343b, #1d5b59); color: white;}
        .hero p {color: #d7ece7; margin-bottom: 0;}
         .result-card {padding: 1.1rem 1.3rem; border-radius: 14px;
                 background: #eef7f5; border: 1px solid #cce4df;}
         .explanation-card {padding: 1rem 1.2rem; border-left: 4px solid #1d7771;
                      background: #f1f8f7; border-radius: 8px;}
         .medical-note {padding: 0.8rem 1rem; border-left: 4px solid #d59b28;
                  background: #fff7e6; border-radius: 6px;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero"><h1>DermaVision AI</h1>'
        '<p>Explainable Deep Learning for Skin Disease Classification</p></div>',
        unsafe_allow_html=True,
    )
    st.write("Upload a dermoscopic image to see the model's top category, class scores, and Grad-CAM explanation.")
    st.warning(
        "**Medical disclaimer:** This application is not a medical diagnostic tool. "
        "Its output must not be used to diagnose, rule out, or treat any condition. "
        "Model scores are not medical certainty. For skin concerns, consult a qualified dermatologist."
    )

    uploaded_file = st.file_uploader(
        "1 · Upload an image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Choose a JPG, PNG, or WebP dermoscopic image (maximum 10 MB).",
    )
    if uploaded_file is None:
        st.info("Choose an image to preview it. Select **Analyze image** when you are ready.")
        return
    if uploaded_file.size > 10 * 1024 * 1024:
        st.error("This image exceeds the 10 MB upload limit.")
        return

    try:
        original_image = load_rgb_image(uploaded_file)
    except ValueError as error:
        st.error(f"Unable to open this file as an image: {error}")
        return

    preview_column, instruction_column = st.columns([1.2, 1])
    with preview_column:
        st.image(original_image, caption="Image preview", width="stretch")
    with instruction_column:
        st.subheader("2 · Analyze")
        st.write("The image is resized and normalized, then processed by the trained ResNet50 model.")
        st.write("Grad-CAM will also highlight image regions that influenced the top model score.")
    if not st.button("Analyze image", type="primary", use_container_width=True):
        return

    try:
        bundle = get_model()
    except FileNotFoundError as error:
        st.error(
            "The trained model is not available yet. Train it first using "
            "`python -m src.train` from the project root."
        )
        st.caption(str(error))
        return
    except (ValueError, RuntimeError) as error:
        st.error(f"Could not load the trained model: {error}")
        return

    try:
        with st.spinner("Analyzing the image…"):
            result = predict_image(original_image, bundle)
            validated_image, image_tensor = prepare_image(original_image, bundle.image_size)
            heatmap, overlay = explain_image(
                bundle.model,
                image_tensor,
                validated_image,
                int(result["class_index"]),
            )
            visual_analysis = analyze_visual_image(validated_image, heatmap)
            explanation = build_prediction_explanation(
                result,
                CLASS_INFO[str(result["class_name"])][0],
                visual_analysis,
            )
    except (ValueError, RuntimeError) as error:
        st.error(f"Could not process this image: {error}")
        return

    st.divider()
    category = str(result["class_name"])
    display_name, category_description = CLASS_INFO[category]
    st.subheader("3 · Analysis result")
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown(f"### Prediction Summary · {display_name}")
    st.write(category_description)
    st.metric(
        f"Model confidence score for {display_name}",
        f"{float(explanation['confidence']):.1%}",
    )
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption(str(explanation["confidence_meaning"]))
    if result["uncertain"]:
        st.info(
            "The model's top score is low under this prototype's illustrative 60% "
            "threshold. Treat the output as uncertain; this threshold is not clinically validated."
        )

    with st.expander("Visual Observations", expanded=True):
        st.caption(str(explanation["segmentation_note"]))
        for observation in explanation["visual_observations"]:
            st.markdown(f"- {observation}")

    with st.expander("Why This Category Was Selected", expanded=True):
        st.write(str(explanation["why_category_selected"]))

    with st.expander("Grad-CAM Explanation", expanded=True):
        left, right = st.columns(2)
        with left:
            st.image(validated_image, caption="Uploaded image", width="stretch")
        with right:
            st.image(overlay, caption="Grad-CAM overlay", width="stretch")
        st.write(str(explanation["gradcam_explanation"]))
        with st.expander("View the heatmap without the overlay"):
            st.image(heatmap, caption="Grad-CAM heatmap", width="stretch")

    with st.expander("Top 3 Model Scores", expanded=True):
        top_three = explanation["top_three"]
        st.dataframe(
            [
                {
                    "Rank": rank,
                    "Category": CLASS_INFO[item["category"]][0],
                    "Model score": f"{item['score']:.1%}",
                }
                for rank, item in enumerate(top_three, start=1)
            ],
            hide_index=True,
            use_container_width=True,
        )
        st.write(str(explanation["comparison_note"]))
        st.caption("These scores are model outputs, not medically verified disease probabilities.")

    with st.expander("All Seven Category Scores"):
        st.bar_chart(
            {
                CLASS_INFO[name][0]: score
                for name, score in result["probabilities"].items()
            },
            horizontal=True,
        )

    with st.expander("Simple Explanation", expanded=True):
        st.write(str(explanation["simple_explanation"]))

    st.subheader("Class information")
    st.write(category_description)
    st.caption("This is general educational information about a dataset category, not an interpretation of this image.")

    st.markdown(
        '<div class="medical-note"><strong>Medical disclaimer:</strong> This educational model output '
        'is not a diagnosis and cannot assess a person. Please consult a qualified dermatologist '
        'for medical concerns.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()