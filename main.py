import streamlit as st
from googleapiclient.discovery import build 
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer 
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# 🔑 Paste your valid API key here
API_KEY = "AIzaSyA66y5ZaszlrGjWelBxMhMkdysBUv6rKys"
youtube = build('youtube', 'v3', developerKey=API_KEY)

# Initialize session state for history
if "history" not in st.session_state:
    st.session_state.history = []

# Function to fetch comments

def fetch_comments(video_id, max_comments=50):
    comments = []
    try:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            textFormat="plainText"
        )
        response = request.execute()

        for item in response.get('items', []):
            try:
                comment = item['snippet']['topLevelComment']['snippet']['textDisplay']
                comments.append(comment)
                if len(comments) >= max_comments:
                    break
            except (KeyError, IndexError, TypeError):
                continue
    except Exception as e:
        st.error(f"Error fetching comments: {e}")

    return " ".join(comments)

# Function to summarize and analyze
def summarize_and_analyze(text):
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    analyzer = SentimentIntensityAnalyzer()

    if len(text.split()) < 50:
        summary = "Not enough content to summarize."
    else:
        max_len = min(150, int(len(text.split()) * 0.7))
        min_len = min(30, max_len - 10) if max_len > 40 else 10

        summary = summarizer(text, max_length=max_len, min_length=min_len, do_sample=False)[0]['summary_text']

    sentiment = analyzer.polarity_scores(text)

    return summary, sentiment

# --------------------- Streamlit Beautified UI ---------------------
st.set_page_config(page_title="🎬 YouTube Summarizer & Sentiment Analyzer", page_icon="🧠", layout="centered")

# Inject CSS for background image and aesthetic styling
st.markdown(
    """
    <style>
    .stApp {
        background-image: url('https://images.unsplash.com/photo-1518972559570-7cc1309f3229?ixlib=rb-4.0.3&auto=format&fit=crop&w=1350&q=80');
        background-size: cover;
        padding: 2rem;
    }
    .main {
        background-color: rgba(255, 255, 255, 0.85);
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    .title-text {
        color: #d62828;
        font-size: 36px;
        text-align: center;
        font-weight: bold;
    }
    .subheader-text {
        color: #023047;
        font-size: 20px;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown("<div class='main'>", unsafe_allow_html=True)

st.markdown("<h1 class='title-text'>📽️ YouTube Comment Summarizer & Sentiment Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p class='subheader-text'>AI-powered insights with interactive visualizations 🚀</p>", unsafe_allow_html=True)

menu = st.radio("Choose an option:", ("🔍 Analyze Video", "📂 View History"))

if menu == "🔍 Analyze Video":
    video_url = st.text_input("📥 Paste YouTube video URL below:")

    if st.button("✨ Analyze Video"):
        if "v=" not in video_url:
            st.error("⚠️ Invalid YouTube URL. Please enter a valid link.")
        else:
            video_id = video_url.split("v=")[1].split("&")[0]

            with st.spinner('🔄 Fetching comments & analyzing...'):
                try:
                    comments_text = fetch_comments(video_id)
                    if not comments_text.strip():
                        st.warning("⚠️ No comments found or comments are disabled for this video.")
                    else:
                        summary, sentiment = summarize_and_analyze(comments_text)

                        st.success("✅ Analysis Complete!")

                        st.markdown("### 📋 **Summary**")
                        st.info(summary)

                        st.markdown("### 📊 **Sentiment Scores**")
                        st.success(f"Positive: {sentiment['pos']:.2f}")
                        st.warning(f"Neutral: {sentiment['neu']:.2f}")
                        st.error(f"Negative: {sentiment['neg']:.2f}")

                        labels = ['Positive', 'Neutral', 'Negative']
                        sizes = [sentiment['pos'], sentiment['neu'], sentiment['neg']]
                        colors = ['lightgreen', 'lightblue', 'lightcoral']

                        # Pie Chart
                        fig1, ax1 = plt.subplots()
                        ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140)
                        ax1.axis('equal')
                        st.pyplot(fig1)

                        # Bar Chart
                        fig2, ax2 = plt.subplots()
                        sns.barplot(x=labels, y=sizes, palette=colors, ax=ax2)
                        ax2.set_title("Sentiment Breakdown")
                        st.pyplot(fig2)

                        # Save to history
                        st.session_state.history.append({
                            "URL": video_url,
                            "Positive": sentiment['pos'],
                            "Neutral": sentiment['neu'],
                            "Negative": sentiment['neg']
                        })

                        # Download option
                        with open("output_summary_sentiment.txt", "w", encoding="utf-8") as file:
                            file.write("📋 YouTube Comment Summary:\n")
                            file.write(summary + "\n\n")
                            file.write("📊 Sentiment Analysis:\n")
                            for key, value in sentiment.items():
                                file.write(f"{key.capitalize()}: {value}\n")
                        with open("output_summary_sentiment.txt", "rb") as file:
                            st.download_button("💾 Download Summary & Sentiment Report", file, file_name="output_summary_sentiment.txt")

                except Exception as e:
                    st.error(f"❌ Error: {e}")

elif menu == "📂 View History":
    if st.session_state.history:
        st.markdown("## 🕘 **Analysis History**")
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, use_container_width=True)

        st.markdown("### 📊 Aggregate Sentiment Comparison")
        fig3, ax3 = plt.subplots()
        df[['Positive', 'Neutral', 'Negative']].plot(kind='bar', stacked=True, ax=ax3)
        ax3.set_xlabel("Analysis Instances")
        ax3.set_ylabel("Sentiment Scores")
        ax3.set_title("Sentiment Distribution Across Analyses")
        st.pyplot(fig3)

    else:
        st.info("ℹ️ No analysis history available yet.")

    if st.button("🔄 Refresh Page"):
        st.experimental_rerun()

st.markdown("</div>", unsafe_allow_html=True)

st.write("---")
st.caption("🎨 Built with Streamlit | Powered by HuggingFace Transformers, VADER, and Matplotlib")
