import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------------------------------------
# 1. SETUP & CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(page_title="Smart Contract Security AI", page_icon="🛡️")

# Load the "Brain" and "Tools" only once (to make the app fast)
@st.cache_resource
def load_resources():
    # Load Model
    model = tf.keras.models.load_model('my_model.keras')
    
    # Load Tokenizer (The Dictionary)
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
        
    # Load Label Encoder (The Answer Key)
    with open('label_encoder.pickle', 'rb') as handle:
        label_encoder = pickle.load(handle)
        
    return model, tokenizer, label_encoder

# Load them now
model, tokenizer, label_encoder = load_resources()

# ---------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------
def clean_code(code):
    """Same cleaning function we used during training"""
    code = re.sub(r'//.*', '', code)             # Remove comments
    code = re.sub(r'/\*[\s\S]*?\*/', '', code)   # Remove block comments
    code = re.sub(r'\s+', ' ', code).strip()     # Remove extra spaces
    return code

# ---------------------------------------------------------
# 3. THE USER INTERFACE (UI)
# ---------------------------------------------------------
st.title("🛡️ Trustworthy Smart Contract Auditor")
st.write("Paste your Solidity code below to scan for vulnerabilities.")

# Input Area
code_input = st.text_area("Solidity Code:", height=300, placeholder="Paste code here...")

# The "Scan" Button
if st.button("🔍 Scan for Vulnerabilities"):
    if not code_input:
        st.warning("Please paste some code first!")
    else:
        with st.spinner("Analyzing logic flow..."):
            # A. Preprocess the input
            cleaned_text = clean_code(code_input)
            sequences = tokenizer.texts_to_sequences([cleaned_text])
            padded_input = pad_sequences(sequences, padding='post', maxlen=500, truncating='post')

            # B. Get Prediction
            prediction = model.predict(padded_input)
            
            # C. Interpret Result
            class_names = label_encoder.classes_
            predicted_index = np.argmax(prediction)
            predicted_label = class_names[predicted_index]
            confidence = np.max(prediction) * 100

            # D. Display Results
            st.markdown("---")
            st.subheader("📝 Audit Report")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(label="Detected Vulnerability", value=predicted_label.upper())
            
            with col2:
                st.metric(label="AI Confidence", value=f"{confidence:.2f}%")

            # Visual Feedback
            if predicted_label == 'reentrancy':
                st.error("🚨 CRITICAL ALERT: Reentrancy Detected! This contract is unsafe.")
                st.info("💡 **Why?** The AI detected a pattern where an external call (call.value) happens before the balance is updated.")
            elif predicted_label == 'access_control':
                st.warning("⚠️ WARNING: Access Control Issue Detected.")
            else:
                st.success("✅ Analysis Complete.")

            # Show the raw probabilities (Explainable AI - Level 1)
            st.markdown("#### 📊 Confidence Breakdown")
            st.bar_chart({label: float(pred) for label, pred in zip(class_names, prediction[0])})