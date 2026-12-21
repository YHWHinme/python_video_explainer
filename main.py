import argparse
import os
import re
from urllib.parse import parse_qs, urlparse

from faster_whisper import WhisperModel
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pytubefix import Playlist
from pytubefix import YouTube as yt
from pytubefix.cli import on_progress

from SETTINGS import SYSTEM_PROMPT

AUDIO_FILE = "audio.mp3"
MAX_TITLE_WORDS = 7

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Explain a YouTube video by downloading audio, transcribing, and summarizing."
    )
    parser.add_argument(
        "url",
            help="YouTube video URL (required)",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        default=False,
        help="Keep youtube audio files created",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Custom title entering of the new video"
    )
    parser.add_argument(
        "--playlist",
        type=bool,
        default=False,
        help="Is the url a playlist"
    )
    parser.add_argument(
        "--model",
        default="small",
        help="Whisper model size (default: small)",
    )
    parser.add_argument(
        "--max-title-words",
        type=int,
        default=MAX_TITLE_WORDS,
        help=f"Maximum words in video title (default: {MAX_TITLE_WORDS})",
    )
    return parser.parse_args()


def brain(prompt):
    # Var init
    model_name = os.getenv("MODEL")
    endpoint = os.getenv("ENDPOINT")
    api_key = os.getenv("OMNIROUTE_API_KEY")

    # Client loading
    llm = ChatOpenAI(model=model_name, base_url=endpoint, api_key=api_key)
    agent = create_agent(model=llm, system_prompt=SYSTEM_PROMPT)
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

def extract_video_id(url: str) -> str:
    """Return the 11-char YouTube video id from any common YouTube url shape.

    Handles youtu.be/<id>, watch?v=<id>, embed/<id>, v/<id>, plus trailing
    query strings, fragments, and surrounding whitespace.
    """
    url = url.strip()
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path = parsed.path.lstrip("/")

    if host.endswith("youtu.be"):
        return path[:11] or _video_id_from_query(parsed)

    if "youtube.com" in host:
        vid = parse_qs(parsed.query).get("v", [None])[0]
        if vid:
            return vid[:11]
        for seg in path.split("/"):
            if re.fullmatch(r"[0-9A-Za-z_-]{11}", seg):
                return seg

    vid = _video_id_from_query(parsed)
    if vid:
        return vid

    match = re.search(r"([0-9A-Za-z_-]{11})", url)
    if match:
        return match.group(1)

    raise ValueError(f"could not extract video id from {url!r}")


def _video_id_from_query(parsed) -> str | None:
    for key in ("v", "video_id"):
        vals = parse_qs(parsed.query).get(key)
        if vals:
            return vals[0][:11]
    return None


def video_download(url) -> str:
    video_id = extract_video_id(url)
    watch_url = f"https://youtube.com/watch?v={video_id}"
    client = yt(watch_url, on_progress_callback=on_progress, use_po_token=False)
    # Apply proof-of-origin token to bypass YouTube bot detection (HTTP 403)
    streams = client.streams.get_audio_only()
    streams.download(filename=AUDIO_FILE)

    return client.title




def summary_playlist(playlist_video_url: str, is_keep: bool = False):
    playlist = Playlist(playlist_video_url)
    os.makedirs("Summaries", exist_ok=True)
    for video in playlist.videos:
        try:
            summary_video(video.watch_url, is_keep=is_keep, title=video.title)
        except Exception as e:
            print(f"Skipping {video.watch_url}: {e}")


def summary_video(single_video_url: str, is_keep: bool, title: str | None = None):
    os.makedirs("Summaries", exist_ok=True)

    if is_keep:
        if not title:
            print("error: --keep requires --title (no YouTube lookup is performed)")
            os._exit(1)
        print("Skipping download; using kept audio.mp3")
        video_title = sanitize_title(title)
        source_title = title
    else:
        downloaded_title = video_download(single_video_url)
        video_title = sanitize_title(title or downloaded_title)
        source_title = title or downloaded_title

    model = WhisperModel("small", device="cpu", compute_type="int8")

    # Putting it to work
    segments, _ = model.transcribe(AUDIO_FILE, beam_size=5)
    whole_segment = " ".join(seg.text for seg in segments)

    ai_resp = brain(whole_segment)

    header = []
    if single_video_url:
        header.append(f"URL: {single_video_url}")
    header.append(f"Title: {source_title}")
    body = "\n".join(header) + "\n\n" + ai_resp

    with open(f"Summaries/{video_title}.md", "w") as f:
        f.write(body)

    if not is_keep:
        os.remove(AUDIO_FILE)

def main():
    args = parse_args()
    if args.playlist:
        summary_playlist(args.url, args.keep)
    else:
        summary_video(args.url, is_keep=args.keep, title=args.title)

if __name__ == "__main__":
    main()
