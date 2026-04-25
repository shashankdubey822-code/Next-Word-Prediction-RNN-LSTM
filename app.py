import streamlit as st
import pickle
import numpy as np
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="🔮",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ------------------------------
# Advanced CSS for Liquid Glass UI
# ------------------------------
st.markdown("""
<style>
    /* Animated Background */
    .stApp {
        background: linear-gradient(-45deg, #1a1a2e, #16213e, #0f3460, #1a1a2e);
        background-size: 400% 400%;
        animation: gradient 15s ease infinite;
    }

    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Glassmorphism Note Section */
    .intro-note {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 25px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 30px;
        line-height: 1.6;
    }

    .intro-note h4 {
        color: #00d2ff !important;
        margin-top: 0;
        font-weight: 700;
        letter-spacing: 1px;
    }

    .intro-note p {
        color: #e0e0e0 !important;
        font-size: 16px;
        margin-bottom: 0;
    }

    /* Main Interaction Card */
    .main-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(15px);
        border-radius: 25px;
        padding: 40px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 15px 35px rgba(0,0,0,0.2);
    }

    /* Input Field Styling */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.07) !important;
        color: #ffffff !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        padding: 18px !important;
        font-size: 16px !important;
        transition: all 0.3s ease;
    }

    .stTextInput > div > div > input:focus {
        border-color: #00d2ff !important;
        background: rgba(255, 255, 255, 0.1) !important;
        box-shadow: 0 0 15px rgba(0, 210, 255, 0.2) !important;
    }

    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%) !important;
        color: white !important;
        border-radius: 12px !important;
        border: none !important;
        padding: 15px 30px !important;
        font-weight: 600 !important;
        width: 100%;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 10px;
    }

    .stButton > button:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px rgba(0, 210, 255, 0.4) !important;
    }

    /* Prediction Animation */
    @keyframes pulse {
        0% { transform: scale(1); opacity: 0.9; }
        50% { transform: scale(1.05); opacity: 1; }
        100% { transform: scale(1); opacity: 0.9; }
    }

    .prediction-box {
        background: linear-gradient(135deg, rgba(0, 255, 128, 0.1), rgba(0, 210, 255, 0.1));
        border-radius: 15px;
        padding: 25px;
        margin-top: 30px;
        border: 1px solid rgba(0, 255, 128, 0.3);
        text-align: center;
        animation: pulse 2s infinite ease-in-out;
    }

    .predicted-word {
        font-size: 42px;
        font-weight: 900;
        color: #00FF80;
        text-shadow: 0 0 20px rgba(0, 255, 128, 0.5);
    }

    /* Global Title Polish */
    h1 {
        background: linear-gradient(to right, #00d2ff, #91eae4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        font-size: 3rem !important;
        margin-bottom: 5px !important;
    }

    /* Hide redundant elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ------------------------------
# Load saved files
# ------------------------------
@st.cache_resource
def load_resources():
    try:
        model = load_model("lstm_model (1).h5")
        with open("tokenizer.pkl", "rb") as f:
            tokenizer = pickle.load(f)
        with open("max_len.pkl", "rb") as f:
            max_len = pickle.load(f)
        return model, tokenizer, max_len
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        return None, None, None

model, tokenizer, max_len = load_resources()

# ------------------------------
# Prediction function
# ------------------------------
def predict_next_word(text):
    if not model or not tokenizer:
        return "Model not ready"
    
    sequence = tokenizer.texts_to_sequences([text])[0]
    sequence = pad_sequences([sequence], maxlen=max_len-1, padding='pre')

    preds = model.predict(sequence, verbose=0)
    predicted_index = np.argmax(preds)

    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word
    return "???"

# ------------------------------
# UI Header
# ------------------------------
st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
st.title("🔮 Next Word Predictor")
st.markdown("<p style='color: rgba(255,255,255,0.6); margin-bottom: 40px;'>AI-Powered Linguistic Forecaster</p>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------
# Personal Note (Intro Section)
# ------------------------------
st.markdown(f"""
    <div class="intro-note">
        <h4>👋 Hello from the Developer</h4>
        <p>
            Hello there! I am <b>Shashank Dubey</b>. I am currently in my learning phase and exploring the depths of 
            Machine Learning. I acknowledge that this model's performance might be limited due to my current 
            system configuration and the fact that it was trained on a concise dataset of 3,000 quotes. 
            Thank you for trying out my project as I continue to improve!
        </p>
    </div>
""", unsafe_allow_html=True)

# ------------------------------
# Main Interaction UI
# ------------------------------
with st.container():
    st.markdown("<div class='main-card'>", unsafe_allow_html=True)
    
    user_input = st.text_input("Enter your context:", placeholder="Type something like 'The path to'...")

    if st.button("Generate Prediction"):
        if user_input.strip() == "":
            st.info("Please provide some text to predict the next word.")
        else:
            with st.spinner("Decoding language patterns..."):
                time.sleep(0.4)
                next_word = predict_next_word(user_input)
                
                st.markdown(f"""
                    <div class='prediction-box'>
                        <p style='margin: 0; font-size: 12px; color: #00d2ff; letter-spacing: 2px;'>POTENTIAL NEXT WORD</p>
                        <div class='predicted-word'>{next_word}</div>
                    </div>
                """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------
# Footer
# ------------------------------
st.markdown("""
<div style='margin-top: 50px; text-align: center; color: rgba(255,255,255,0.3); font-size: 11px; font-weight: 300;'>
    ENGINEERED BY SHASHANK DUBEY • LSTM NEURAL ARCHITECTURE • BUILT WITH STREAMLIT
</div>
""", unsafe_allow_html=True)
