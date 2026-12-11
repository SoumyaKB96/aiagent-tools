from datetime import datetime
from ddgs import DDGS 
import wikipedia
from langchain.tools import tool
import trafilatura

@tool
def search_web(query: str) -> str:
    """Search the web for current information on a given query."""
    try:
        results = DDGS(timeout=15).text(query, max_results=2, backend="brave, yahoo")
        return "\n".join([r["href"] for r in results]) if results else "No URLs found."
    except Exception as e:
        return f"Search error: {e}"


@tool
def read_webpage(url: str) -> str:
    """Fetch and extract the main readable text from a webpage URL."""
    if not url.startswith(("http://", "https://")):
        return "Invalid URL: must start with http:// or https://. Use search_web first to find a valid URL."
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return f"Failed to fetch webpage at {url}."
        text = trafilatura.extract(downloaded)
        return text[:4000] if text else "No readable text found on that page."
    except Exception as e:
        return f"Error reading webpage: {e}"