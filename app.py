import streamlit as st
import pandas as pd
from typing import List

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

# STREAMLIT UI SETUP
st.set_page_config(page_title="AI Feedback Analyzer", page_icon="📊", layout="wide")
st.title("📊 NVIDIA LLM Customer Insight Pipeline")
st.markdown("Upload customer reviews and let NVIDIA Llama 3.1 automatically extract sentiment, categorize products, and pinpoint problematic store locations.")

# PYDANTIC MODELS
class EmailData(BaseModel):
    sentiment: str = Field(description="The sentiment of the email: 'positive', 'neutral', or 'negative'")
    product_category: str = Field(description="The general product category (e.g., 'clothing', 'furniture', 'electronics'). Return 'None' if N/A.")
    store_location: str = Field(description="The store city or location mentioned. Return 'None' if N/A.")

class EmailAnalysis(BaseModel):
    results: List[EmailData] = Field(description="List of extracted data for each email provided")

# 2. PYTHON AGGREGATION LOGIC
def analyze_complaints(data: dict) -> dict:
    sentiment_distribution = {"positive": 0, "neutral": 0, "negative": 0}
    category_complaints = {}
    location_complaints = {}

    for item in data.get("results", []):
        sentiment = item.get("sentiment", "neutral").lower()
        
        # Track overall sentiment
        if sentiment in sentiment_distribution:
            sentiment_distribution[sentiment] += 1

        # Only tally categories and locations for negative reviews
        if sentiment == "negative":
            cat = item.get("product_category", "None").lower()
            loc = item.get("store_location", "None").title()

            if cat and cat != "none":
                category_complaints[cat] = category_complaints.get(cat, 0) + 1
            if loc and loc != "None":
                location_complaints[loc] = location_complaints.get(loc, 0) + 1

    # Sort the complaints from highest to lowest
    sorted_categories = dict(sorted(category_complaints.items(), key=lambda x: x[1], reverse=True))
    sorted_locations = dict(sorted(location_complaints.items(), key=lambda x: x[1], reverse=True))

    return {
        "total_emails_processed": len(data.get("results", [])),
        "sentiment_overview": sentiment_distribution,
        "top_problem_categories": sorted_categories,
        "top_problem_locations": sorted_locations,
        "raw_parsed_data": data.get("results", [])
    }

def format_input(x):
    return x if isinstance(x, dict) else {"emails": x}

# STREAMLIT
default_text = """I bought a shirt in Jakarta and it ripped the next day. Terrible quality!
The staff at the Austin store were so helpful when I was buying my new couch.
My jeans shrunk in the wash immediately. Bought them in Jakarta. Very unhappy.
I bought my iphone 14 pro max but why the package havent arrived yet? its been 67 months im waiting here in Semarang"""

user_input = st.text_area("Paste customer reviews (one per line):", value=default_text, height=150)

if st.button("Run AI Analysis 🚀"):
    if not user_input.strip():
        st.warning("⚠️ Please enter some reviews.")
    else:
        with st.spinner("Llama 3.1 is reading the reviews..."):
            try:
                # 4. INITIALIZE LLM
                api_key = st.secrets["NVIDIA_API_KEY"]
                llm = ChatNVIDIA(
                    base_url="https://integrate.api.nvidia.com/v1", 
                    api_key=api_key, 
                    model='meta/llama-3.1-8b-instruct', 
                    temperature=0
                )
                
                # SET UP PARSER & PROMPT
                parser = JsonOutputParser(pydantic_object=EmailAnalysis)
                prompt = ChatPromptTemplate.from_template(
                    "You are an expert data analyst. Read the following customer reviews.\n"
                    "For each email, identify sentiment, general product category, and store location.\n\n"
                    "{format_instructions}\n\n"
                    "Emails:\n{emails}"
                ).partial(format_instructions=parser.get_format_instructions())

                # 6. LCEL CHAIN
                chain = (
                    RunnableLambda(format_input)  
                    | prompt                      
                    | llm                         
                    | parser                      
                    | RunnableLambda(analyze_complaints)  
                )
                
                # INVOKE THE CHAIN
                email_list = [e.strip() for e in user_input.split('\n') if e.strip()]
                results = chain.invoke(email_list)

                # RENDER RESULTS
                st.success("Analysis Complete!")
                st.divider()

                # Metric Cards
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Reviews Processed", results["total_emails_processed"])
                
                top_cat = next(iter(results["top_problem_categories"]), "N/A") if results["top_problem_categories"] else "N/A"
                col2.metric("Most Complained Product", top_cat.title())

                top_loc = next(iter(results["top_problem_locations"]), "N/A") if results["top_problem_locations"] else "N/A"
                col3.metric("Highest Complaint Location", top_loc)

                st.divider()
                
                # Data Visualizations
                col_chart1, col_chart2 = st.columns(2)

                with col_chart1:
                    st.subheader("Sentiment Breakdown")
                    df_sentiment = pd.DataFrame(list(results["sentiment_overview"].items()), columns=["Sentiment", "Count"]).set_index("Sentiment")
                    st.bar_chart(df_sentiment, color="#1f77b4")

                with col_chart2:
                    st.subheader("Negative Feedback by Category")
                    if results["top_problem_categories"]:
                        df_cat = pd.DataFrame(list(results["top_problem_categories"].items()), columns=["Category", "Complaints"]).set_index("Category")
                        st.bar_chart(df_cat, color="#ff7f0e")
                    else:
                        st.info("No product complaints detected!")

                # Expandable Raw Data Debugger
                with st.expander("🔍 View Raw Extracted JSON Data"):
                    st.json(results["raw_parsed_data"])

            except Exception as e:
                st.error(f"An error occurred: {e}")