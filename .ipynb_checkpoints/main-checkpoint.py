from googleapiclient.discovery import build 
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer 

# 🔑 Paste your API key here
API_KEY = "AIzaSyA66y5ZaszlrGjWelBxMhMkdysBUv6rKys"
youtube = build('youtube', 'v3', developerKey=API_KEY)

# Function to fetch comments
def fetch_comments(video_id, max_comments=50):
    comments = []
    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=100,
        textFormat="plainText"
    )
    response = request.execute()

    for item in response['items']:
        comment = item['snippet']['topLevelComment']['snippet']['textDisplay']
        comments.append(comment)
        if len(comments) >= max_comments:
            break
    return " ".join(comments)

# Summarization and Sentiment
def summarize_and_analyze(text):
    summarizer = pipeline("summarization")
    analyzer = SentimentIntensityAnalyzer()

    summary = summarizer(text, max_length=150, min_length=30, do_sample=False)[0]['summary_text']
    sentiment = analyzer.polarity_scores(text)

    return summary, sentiment

# Main function
if __name__ == "__main__": 
    print(" paste youtube video URL below")
    video_url = input("📥 Paste YouTube video URL: ")
    video_id = video_url.split("v=")[1].split("&")[0]

    print("🔄 Fetching comments...")
    comments_text = fetch_comments(video_id)
    
    print("🤖 Summarizing and Analyzing...")
    summary, sentiment = summarize_and_analyze(comments_text)

    print("\n📋 Summary:\n", summary)
    print("\n📊 Sentiment:\n", sentiment)