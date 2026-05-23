# 📊 NVIDIA LLM Customer Insight Pipeline

**Live Application:** [https://nvidia-llm-customer-insight-pipeline.streamlit.app/](https://nvidia-llm-customer-insight-pipeline.streamlit.app/)

## Overview
The **NVIDIA LLM Customer Insight Pipeline** is an end-to-end Natural Language Processing (NLP) dashboard that automatically extracts actionable business intelligence from unstructured customer feedback. 

Built using LangChain Expression Language (LCEL) and the NVIDIA Llama 3.1 8B model, this tool processes messy text reviews to identify sentiment distribution, pinpoint problematic product categories, and flag store locations driving negative feedback. It bridges the gap between raw AI inference and deterministic, production-ready data pipelines.

## ✨ Key Features
* **Automated Data Extraction:** Transforms unpredictable, free-text customer emails into strictly typed JSON data.
* **Deterministic Output Validation:** Utilizes Pydantic schemas to ensure the LLM's output rigidly adheres to expected data structures (Sentiment, Category, Location).
* **Interactive Data Visualization:** Features a responsive Streamlit frontend that aggregates data and renders dynamic charts for immediate business analysis.
* **Modular Pipeline Architecture:** Built with LCEL (LangChain Expression Language) for clean, maintainable, and scalable AI workflows.

## 🛠️ Tech Stack
* **Language:** Python
* **AI/LLM:** NVIDIA AI Endpoints (Llama-3.1-8b-instruct)
* **Framework:** LangChain (LCEL)
* **Data Validation:** Pydantic
* **Frontend UI:** Streamlit, Pandas

## 🚀 How to Run Locally

If you want to clone this repository and run the application on your local machine, follow these steps:

### 1. Clone the Repository
`git clone https://github.com/lowwwkyy/NVIDIA-LLM-Customer-Insight-Pipeline.git`

`cd NVIDIA-LLM-Customer-Insight-Pipeline`

### 2. Install Dependencies
Ensure you have Python installed, then run:

`pip install -r requirements.txt`

### 3. Set Up Your API Key
You will need a free NVIDIA API key from [build.nvidia.com](https://build.nvidia.com/). 
Create a `.streamlit` folder in the root directory and add a `secrets.toml` file:

`mkdir .streamlit`

`touch .streamlit/secrets.toml`

Add your API key to the `secrets.toml` file:

`NVIDIA_API_KEY = "your-nvidia-api-key-here"`

### 4. Launch the App
`streamlit run app.py`

The application will automatically open in your browser at `http://localhost:8501`.

## 📂 Project Structure
* `app.py`: The main Streamlit application containing the UI and the LCEL pipeline.
* `requirements.txt`: Python package dependencies.
* `.gitignore`: Ensures sensitive files (like API keys and local caches) are not committed to version control.
