import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
import os

try:
    from lstm_text_generator import load_and_preprocess_data, generate_text
except ImportError:
    st.error("Could not import functions from lstm_text_generator.py. Make sure the file exists in the same directory.")
    st.stop()

st.set_page_config(page_title="Shakespeare LSTM Generator", page_icon="🎭", layout="centered")

st.title("🎭 Shakespeare Text Generator")
st.markdown("Test the LSTM text generation models trained on Shakespeare's Complete Works.")

@st.cache_resource(show_spinner="Loading and tokenizing dataset...")
def get_tokenizer():
    file_path = 'pg100.txt'
    if not os.path.exists(file_path):
        st.error(f"Dataset {file_path} not found.")
        st.stop()
        
    text = load_and_preprocess_data(file_path, num_words_to_use=300000)
    
    VOCAB_SIZE = 5000
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts([text])
    return tokenizer

@st.cache_resource(show_spinner="Loading trained models...")
def load_trained_models():
    base_model = tf.keras.models.load_model('best_base_model.keras')
    deeper_model = tf.keras.models.load_model('best_deeper_model.keras')
    return base_model, deeper_model

tokenizer = get_tokenizer()

try:
    base_model, deeper_model = load_trained_models()
except Exception as e:
    st.error(f"Failed to load models. Ensure they have been trained and saved. Error: {e}")
    st.stop()

st.sidebar.header("Generation Settings")

model_choice = st.sidebar.radio(
    "Select Model Architecture:", 
    ("Base Model (1 Layer)", "Deeper Model (2 Layers)")
)

temperature = st.sidebar.slider(
    "Temperature:", 
    min_value=0.1, max_value=2.0, value=0.7, step=0.1,
    help="Higher values create more random text, lower values are more conservative."
)

num_words = st.sidebar.slider(
    "Words to Generate:", 
    min_value=10, max_value=100, value=30, step=5
)

st.subheader("Input Seed Sequence")

seed_text = st.text_input(
    "Enter a starting phrase:", 
    value="to be or not to be that is the question"
)

if st.button("Generate Text", type="primary"):
    if not seed_text.strip():
        st.warning("Please enter a valid seed text.")
    else:
        with st.spinner("Generating text..."):
            SEQ_LENGTH = 30
            
            active_model = base_model if "Base" in model_choice else deeper_model
            
            try:
                result = generate_text(
                    active_model, 
                    tokenizer, 
                    seed_text, 
                    seq_length=SEQ_LENGTH, 
                    num_words_to_generate=num_words, 
                    temperature=temperature
                )
                
                st.success("Generation Complete!")
                st.markdown("### Generated Output:")
                st.info(result)
            except Exception as e:
                st.error(f"Error during text generation: {e}")