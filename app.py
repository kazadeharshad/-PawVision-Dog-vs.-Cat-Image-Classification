
import hashlib
import streamlit as st
from PIL import Image, UnidentifiedImageError

from model import load_model, predict_image


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="PawVision | Dog vs Cat Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource
def get_model():
    """Load the trained CNN model once and reuse it."""
    return load_model()


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F5F7FB;
    color: #172033;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Headings */
h1, h2, h3 {
    color: #172033 !important;
    font-weight: 700;
}

/* General text */
p, label {
    color: #344054 !important;
}

/* Caption */
.stCaption {
    color: #667085 !important;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
    background-color: #FFFFFF;
    border: 1px dashed #9AA8BD;
    border-radius: 12px;
}

[data-testid="stFileUploaderDropzone"] * {
    color: #344054 !important;
}

/* Buttons */
div.stButton > button {
    width: 100%;
    height: 3rem;
    border-radius: 10px;
    background-color: #365CF5;
    color: #FFFFFF !important;
    font-weight: 600;
    border: none;
    transition: background-color 0.2s ease;
}

div.stButton > button:hover {
    background-color: #2448D8;
    color: #FFFFFF !important;
    border: none;
}

/* Information messages */
div[data-testid="stAlert"] {
    background-color: #E8F0FF !important;
    border: 1px solid #CBD9F5 !important;
    border-radius: 10px;
}

div[data-testid="stAlert"] * {
    color: #172033 !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 15px;
    border: 1px solid #E4E7EC;
    border-radius: 10px;
}

[data-testid="stMetricLabel"] {
    color: #667085 !important;
}

[data-testid="stMetricValue"] {
    color: #172033 !important;
}

/* Progress bar */
div[data-testid="stProgressBar"] {
    background-color: #E4E7EC;
}

/* Dividers */
hr {
    border-color: #D0D5DD;
}

/* Footer */
.footer {
    text-align: center;
    color: #667085;
    font-size: 14px;
    padding-top: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================

st.title("🐾 PawVision")

st.subheader("Dog vs. Cat Image Classification")

st.write(
    "Upload an image of a dog or cat and let our "
    "Convolutional Neural Network classify it."
)

st.divider()


# ==================================================
# IMAGE UPLOAD
# ==================================================

left, right = st.columns([1, 1.2], gap="large")

uploaded_file = None
image = None
image_id = None

with left:

    st.markdown("### 📤 Upload Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPG, JPEG or PNG image."
    )

    st.caption("Supported formats: JPG, JPEG and PNG")

    if uploaded_file is not None:

        try:
            image_bytes = uploaded_file.getvalue()

            # Unique identifier for each uploaded image
            image_id = hashlib.sha256(image_bytes).hexdigest()

            image = Image.open(uploaded_file).convert("RGB")

            # Clear old prediction when the image changes
            previous_id = st.session_state.get(
                "prediction_image_id"
            )

            if previous_id != image_id:

                st.session_state.pop("prediction", None)

                st.session_state["prediction_image_id"] = image_id

        except (UnidentifiedImageError, OSError):
            st.error(
                "Invalid image. Please upload a valid image."
            )

        except Exception as error:
            st.error(f"Unable to load image: {error}")

    else:
        st.session_state.pop("prediction", None)
        st.session_state.pop("prediction_image_id", None)


# ==================================================
# IMAGE PREVIEW
# ==================================================

with right:

    st.markdown("### 🖼️ Image Preview")

    if image is not None:

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        st.markdown("### 📋 Image Information")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Width",
                f"{image.width} px"
            )

        with col2:
            st.metric(
                "Height",
                f"{image.height} px"
            )

        st.caption(f"Filename: {uploaded_file.name}")

    else:

        st.info(
            "Upload an image to see its preview here."
        )


# ==================================================
# PREDICTION
# ==================================================

st.divider()

st.markdown("### 🧠 Prediction Result")

if image is not None:

    if st.button(
        "🔍 Classify Image",
        use_container_width=True
    ):

        try:

            with st.spinner("Analyzing image..."):

                # Load trained CNN model
                model, class_names, image_size = get_model()

                # Generate prediction
                predicted_label, confidence = predict_image(
                    image,
                    model,
                    class_names,
                    image_size
                )

                # Store prediction in session state
                st.session_state["prediction"] = {
                    "image_id": image_id,
                    "label": predicted_label,
                    "confidence": float(confidence)
                }

        except FileNotFoundError as error:

            st.error("Trained model file not found.")

            st.code(str(error))

        except Exception as error:

            st.error("Unable to generate prediction.")

            with st.expander("View technical error"):
                st.exception(error)

    # Display prediction
    prediction = st.session_state.get("prediction")

    if (
        prediction is not None
        and prediction["image_id"] == image_id
    ):

        label = prediction["label"]
        confidence = prediction["confidence"]

        st.success(f"Prediction: {label}")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Class",
                label
            )

        with col2:
            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

        st.markdown("#### Confidence Score")

        st.progress(
            min(max(confidence / 100, 0.0), 1.0)
        )

        st.caption(
            "Confidence is the model's softmax probability "
            "for the predicted class, not a guarantee of correctness."
        )

    else:

        st.info(
            "Your image is ready. Click 'Classify Image' "
            "to generate a prediction."
        )

else:

    st.info(
        "Please upload an image before classification."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        PawVision | Powered by PyTorch and CNN
        <br>
        Dog vs. Cat Image Classification
    </div>
    """,
    unsafe_allow_html=True
)
