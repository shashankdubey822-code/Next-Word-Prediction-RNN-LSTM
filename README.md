# 🔮 Next Word Predictor (Liquid Glass UI)

An advanced Next Word Prediction application built using LSTM (Long Short-Term Memory) neural networks and a modern, high-performance Streamlit interface.

## 🚀 Overview

This project implements a sequence-to-sequence prediction model trained on a dataset of 3,000 quotes. It features a unique **Liquid Glass (Glassmorphism)** user interface with animated backgrounds and interactive elements.

> **Note from the Developer:**
> "Hello there! I am **Shashank Dubey**. I am currently in my learning phase and exploring the depths of Machine Learning. I acknowledge that this model's performance might be limited due to current system configurations and the fact that it was trained on a concise dataset of 3,000 quotes. Thank you for trying out my project!"

## ✨ Features

- **LSTM Neural Network:** Uses deep learning to predict the most likely next word in a sentence.
- **Glassmorphism UI:** A sleek "Liquid Glass" interface with backdrop blur and semi-transparent elements.
- **Animated Backgrounds:** Smooth, moving linear gradients for a modern feel.
- **Responsive Design:** Optimized for a centered, clean user experience.
- **Real-time Prediction:** Instant feedback with aesthetic loading animations.

## 🛠️ Technical Stack

- **Framework:** Streamlit
- **Deep Learning:** TensorFlow / Keras (LSTM)
- **Data Processing:** NumPy, Pickle
- **Styling:** Custom CSS (Liquid Glass effects)

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd Next_word_prediction-main
   ```

2. **Install dependencies:**
   ```bash
   pip install streamlit tensorflow numpy
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```

## 📂 Project Structure

- `app.py`: Main Streamlit application with UI and prediction logic.
- `lstm_model (1).h5`: The trained LSTM model file.
- `tokenizer.pkl`: Tokenizer used for text-to-sequence conversion.
- `max_len.pkl`: Stores the maximum sequence length for padding.
- `qoute_dataset.csv`: The dataset used for training (3,000 quotes).

## 👨‍💻 Developer

**Shashank Dubey**
*Machine Learning Enthusiast & Developer*

---
Built with ❤️ using Python and TensorFlow
