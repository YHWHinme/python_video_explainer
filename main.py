import os
import re

from faster_whisper import WhisperModel
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pytubefix import YouTube as yt

AUDIO_FILE = "audio.mp3"
MAX_TITLE_WORDS = 7

def brain(prompt):
    # Var init
    sys_pr = "You're job is to summarize the youtube video transcript you'll be getting, focus on the concepts the user is trying to get across, and make sure you give markdown that is able to be understood at a glance"
    model_name = os.getenv("MODEL")
    endpoint = os.getenv("ENDPOINT")
    api_key = os.getenv("OMNIROUTE_API_KEY")

    # Client loading
    llm = ChatOpenAI(model=model_name, base_url=endpoint, api_key=api_key)
    agent = create_agent(model=llm, system_prompt=sys_pr)
    resp = agent.invoke({"messages": [HumanMessage(content=prompt)]})
    messages = resp.get("messages", []) if isinstance(resp, dict) else getattr(resp, "messages", [])
    ai_msg = messages[-1] if messages else None
    return ai_msg.content if ai_msg and hasattr(ai_msg, "content") else str(resp)

def sanitize_title(title: str, max_words: int = MAX_TITLE_WORDS) -> str:
    """Strip special characters from the title and cap it at max_words words."""
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", title or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    words = cleaned.split()[:max_words]
    return " ".join(words) or "video"

def video_download(url) -> str:
    client = yt(url)
    streams = client.streams.get_audio_only()
    streams.download(filename=AUDIO_FILE)

    return client.title

def main():
    # Var initing
    url = "https://www.youtube.com/watch?v=AprRmGCTVP8"

    # Data gathering
    video_title = sanitize_title(video_download(url))
    model = WhisperModel("small", device="cpu", compute_type="int8")

    # Putting it to work
    segments, _ = model.transcribe(AUDIO_FILE, beam_size=5)
    whole_segment = " ".join(seg.text for seg in segments)

    ai_resp = brain(whole_segment)
    with open(f"Summaries/{video_title}.md", "w") as f:
        f.write(ai_resp)

if __name__ == "__main__":
    main()
