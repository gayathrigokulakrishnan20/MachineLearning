# %%
!pip install -r requirements.txt
# %%
import streamlit as st 
from dotenv import load_dotenv
# %%
load_dotenv()
# %%
import google.generativeai as genai
# %%
import os
# %%
from youtube_transcript_api import YouTubeTranscriptApi
# %%
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
# %%
prompt="Please summarize this video transcript to 250 or less, highlighting key points"
# %%
def extract_transcript_details(video_url):
    try:
        video_id=video_url.split("=")[1]
        transcript_text=YouTubeTranscriptApi.get_transcript(video_id)
        transcript=" ".join([t["text"] for t in transcript_text])
        return transcript
    except Exception as e:
        raise e
# %%
def generate_gemini_content(transcript_text,prompt):
    model=genai.GenerativeModel("gemini-1.5-flash")
    response=model.generate_content(prompt+transcript_text)
    return response
# %%
transcript_text=extract_transcript_details("https://www.youtube.com/watch?v=_Ahl73azv7U")
if transcript_text:
    summary=generate_gemini_content(transcript_text,prompt)
    print("## Detailed Notes")
    print(summary)
# %%
