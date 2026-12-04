# %%
import google.generativeai as genai
import streamlit as st
# %%
import os
# %%
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
# %%
generation_config={
    "temperature":1,
    "top_p":0.95,
    "top_k":40,
    "max_output_token":8192,
    "response_mine_type":"text/plain"
}
# %%
safety_settings=[
    {
        "category":"HARM_CATEGORY_HARRASMENT",
        "threshold":"BLOCK_MEDIUM_ABOVE"
    },
    
    {
        "category":"HARM_CATEGORY_HATE_SPEECH",
        "threshold":"BLOCK_MEDIUM_ABOVE"
    },
    
    {
        "category":"HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "threshold":"BLOCK_MEDIUM_ABOVE"
    },
    {
        "category":"HARM_CATEGORY_DANGEROUS_CONTENT",
        "threshold":"BLOCK_MEDIUM_ABOVE"
    }
    
    
]
# %%
from PIL import Image
import requests
import pathlib
# %%
img_bytes = requests.get("C:\\Users\\gayugokul\\new_image.jpg").content

img_path = pathlib.Path('new_image.jpg')
img_path.write_bytes(img_bytes)
from IPython.display import display, Markdown
image = Image.open(img_path)
image.thumbnail([512,512])
display(image)
# %%
img = genai.FileData{
    MIMEType: mime.TypeByExtension(filepath.Ext("new_image.jpg")),
    FileURI:  "gs:C:\\Users\\gayugokul\\new_image.jpg",
}
# %%
model=genai.GenerativeModel("gemini-1.5-flash")
response =model.generate_content(
    contents=[
        image,
        "Write a short and engaging blog post based on this picture."
    ]
)


Markdown(response.text)
# %%
