import base64
import os
from pathlib import Path

import requests
import streamlit as st




API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000",
)

ASSET_DIR = Path(__file__).resolve().parent / "assets"


MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "bert": "BERT",
}


MODEL_BACKGROUND_FILES = {
    "logistic_regression": "logistic_regression.png",
    "linear_svm": "linear_svm.png",
    "bert": "bert.png",
}




st.set_page_config(
    page_title="Amazon Review Rating",
    page_icon="◼",
    layout="wide",
)




def image_to_base64(image_path):
    if not image_path.exists():
        return ""

    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(
            image_file.read()
        ).decode()

    return encoded


def get_background_image(model_name):
    filename = MODEL_BACKGROUND_FILES[model_name]
    image_path = ASSET_DIR / filename

    encoded_image = image_to_base64(image_path)

    if not encoded_image:
        return "none"

    return f"url('data:image/png;base64,{encoded_image}')"


def select_model(model_name):
    st.session_state.previous_model = (
        st.session_state.selected_model
    )

    st.session_state.selected_model = model_name


def build_css(current_model, previous_model):
    old_background = get_background_image(previous_model)
    new_background = get_background_image(current_model)

    animation_name = f"reveal_{current_model}"

    return f"""
    <style>

    /* Global page */
    .stApp {{
        background-color: #0b0b0b;

        background-image:
            linear-gradient(
                rgba(11, 11, 11, 0.42),
                rgba(11, 11, 11, 0.62)
            ),
            {old_background};

        background-size: cover;
        background-position: center;
        background-attachment: fixed;

        position: relative;
        min-height: 100vh;
        overflow: hidden;
    }}

    .stApp::before {{
        content: "";
        position: fixed;
        inset: 0;
        z-index: 0;
        pointer-events: none;

        background-image:
            linear-gradient(
                rgba(11, 11, 11, 0.42),
                rgba(11, 11, 11, 0.62)
            ),
            {new_background};

        background-size: cover;
        background-position: center;
        background-attachment: fixed;

        animation: {animation_name} 1.2s
            cubic-bezier(0.22, 1, 0.36, 1)
            forwards;
    }}

    .stApp > div {{
        position: relative;
        z-index: 1;
    }}

    @keyframes {animation_name} {{
        from {{
            clip-path: inset(0 100% 100% 0);
        }}

        to {{
            clip-path: inset(0 0 0 0);
        }}
    }}

    /* Hide Streamlit default header */
    header[data-testid="stHeader"] {{
        background: transparent;
    }}

    /* Main content width */
    .block-container {{
        max-width: 1180px;
        padding-top: 3rem;
        padding-bottom: 4rem;
    }}

    /* Main title */
    .main-title {{
        color: #f4f4f4;
        font-size: 3.2rem;
        font-weight: 500;
        letter-spacing: -0.04em;
        line-height: 1.05;
        margin-bottom: 0.5rem;
    }}

    .subtitle {{
        color: #999999;
        font-size: 1rem;
        letter-spacing: 0.02em;
        margin-bottom: 2.5rem;
    }}

    /* Section labels */
    .section-label {{
        color: #a8a8a8;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        margin-top: 1.5rem;
        margin-bottom: 0.8rem;
    }}

    /* Model status */
    .selected-model {{
        border-left: 2px solid #eeeeee;
        color: #dddddd;
        font-size: 0.9rem;
        letter-spacing: 0.04em;
        margin: 1rem 0 1.5rem 0;
        padding: 0.65rem 1rem;
    }}

    /* Buttons */
    .stButton > button {{
        background: rgba(20, 20, 20, 0.78);
        border: 1px solid #555555;
        border-radius: 2px;
        color: #cfcfcf;
        min-height: 3rem;
        transition: all 0.2s ease;
    }}

    .stButton > button:hover {{
        background: #252525;
        border-color: #eeeeee;
        color: #ffffff;
    }}

    .stButton > button[kind="primary"] {{
        background: #f0f0f0;
        border-color: #f0f0f0;
        color: #0b0b0b;
        font-weight: 600;
    }}

    .stButton > button[kind="primary"]:hover {{
        background: #ffffff;
        border-color: #ffffff;
        color: #000000;
    }}

    /* Text area */
    textarea {{
        background: rgba(16, 16, 16, 0.82) !important;
        border: 1px solid #555555 !important;
        border-radius: 2px !important;
        color: #eeeeee !important;
        font-size: 1.25rem !important;
        line-height: 1.6 !important;
        padding: 1rem !important;
    }}

    textarea:focus {{
        border-color: #eeeeee !important;
        box-shadow: none !important;
    }}

    /* Prediction result cards */
    .result-card {{
        background: rgba(18, 18, 18, 0.86);
        border: 1px solid #505050;
        min-height: 150px;
        padding: 1.5rem;
    }}

    .result-label {{
        color: #999999;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.16em;
        text-transform: uppercase;
    }}

    .result-value {{
        color: #f5f5f5;
        font-size: 3.2rem;
        font-weight: 500;
        letter-spacing: -0.04em;
        margin-top: 1rem;
    }}

    .confidence-value {{
        color: #f5f5f5;
        font-size: 3.2rem;
        font-weight: 500;
        letter-spacing: -0.04em;
        margin-top: 1rem;
    }}

    .terms-box {{
        background: rgba(18, 18, 18, 0.75);
        border-top: 1px solid #555555;
        color: #bbbbbb;
        margin-top: 1.5rem;
        padding: 1rem 0;
    }}

    /* Remove colored Streamlit alert backgrounds */
    div[data-testid="stAlert"] {{
        background: rgba(25, 25, 25, 0.9);
        border: 1px solid #555555;
        color: #dddddd;
    }}

    </style>
    """



if "selected_model" not in st.session_state:
    st.session_state.selected_model = "bert"

if "previous_model" not in st.session_state:
    st.session_state.previous_model = "bert"

selected_model = st.session_state.selected_model
previous_model = st.session_state.previous_model

st.markdown(
    build_css(
        current_model=selected_model,
        previous_model=previous_model,
    ),
    unsafe_allow_html=True,
)




st.markdown(
    '<div class="main-title">'
    'Amazon Review Rating Prediction'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Predict the star rating of a product review with machine learning.'
    '</div>',
    unsafe_allow_html=True,
)




st.markdown(
    '<div class="section-label">Select model</div>',
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3)

with col1:
    st.button(
        "Logistic Regression",
        key="logistic_regression_button",
        on_click=select_model,
        args=("logistic_regression",),
        type=(
            "primary"
            if selected_model == "logistic_regression"
            else "secondary"
        ),
        use_container_width=True,
    )

with col2:
    st.button(
        "Linear SVM",
        key="linear_svm_button",
        on_click=select_model,
        args=("linear_svm",),
        type=(
            "primary"
            if selected_model == "linear_svm"
            else "secondary"
        ),
        use_container_width=True,
    )

with col3:
    st.button(
        "BERT",
        key="bert_button",
        on_click=select_model,
        args=("bert",),
        type=(
            "primary"
            if selected_model == "bert"
            else "secondary"
        ),
        use_container_width=True,
    )


selected_model = st.session_state.selected_model

st.markdown(
    f'<div class="selected-model">'
    f'Selected model&nbsp;&nbsp;·&nbsp;&nbsp;'
    f'{MODEL_DISPLAY_NAMES[selected_model]}'
    f'</div>',
    unsafe_allow_html=True,
)



st.markdown(
    '<div class="section-label">Enter review</div>',
    unsafe_allow_html=True,
)

review_text = st.text_area(
    "Review",
    height=180,
    placeholder="Write or paste an Amazon product review...",
    label_visibility="collapsed",
)



if st.button(
    "Predict rating",
    type="primary",
    use_container_width=True,
):
    if not review_text.strip():
        st.warning("Please enter a review.")

    else:
        payload = {
            "review": review_text,
            "model": selected_model,
        }

        try:
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=120,
            )

            response.raise_for_status()
            result = response.json()

            predicted_rating = result["predicted_rating"]
            confidence = result.get("confidence")

            st.markdown(
                '<div class="section-label">Prediction result</div>',
                unsafe_allow_html=True,
            )

            col1, col2 = st.columns(2)

            with col1:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">
                            Predicted rating
                        </div>
                        <div class="result-value">
                            {predicted_rating} / 5
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col2:
                if confidence is not None:
                    confidence_text = f"{confidence:.2%}"
                else:
                    confidence_text = "N/A"

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">
                            Confidence
                        </div>
                        <div class="confidence-value">
                            {confidence_text}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            confidence_note = result.get("confidence_note")

            if confidence_note:
                st.caption(confidence_note)

            influential_terms = (
                result.get("influential_terms")
                or result.get("top_terms")
            )

            if influential_terms:
                if isinstance(influential_terms, list):
                    terms_text = " · ".join(
                        str(term)
                        for term in influential_terms
                    )
                else:
                    terms_text = str(influential_terms)

                st.markdown(
                    f"""
                    <div class="terms-box">
                        <div class="result-label">
                            Influential terms
                        </div>
                        <div style="margin-top: 0.7rem;">
                            {terms_text}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        except requests.exceptions.RequestException as error:
            st.error(f"API request failed: {error}")

        except Exception as error:
            st.error(f"Unexpected error: {error}")