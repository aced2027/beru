import asyncio
import logging

from livekit.agents import RunContext, function_tool

logger = logging.getLogger("agent")


def _sync_search(query: str, max_results: int = 5) -> list[dict]:
    """Run the blocking DuckDuckGo search in a thread-safe way."""
    from ddgs import DDGS

    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


@function_tool
async def search_web(context: RunContext, query: str):
    """Search the web for information using DuckDuckGo. Use this when the user asks to look something up or find information online.

    Args:
        query: What to search for, for example "latest AI news" or "Python documentation".
    """
    try:
        results = await asyncio.to_thread(_sync_search, query)

        if not results:
            return f"No results found for '{query}'."

        summary = f"Search results for '{query}':\n\n"
        for i, result in enumerate(results, 1):
            title = result.get("title", "No title")
            body = result.get("body", "No description")
            summary += f"{i}. {title}\n{body}\n\n"

        return summary.strip()
    except Exception as e:
        logger.error(f"DuckDuckGo search error for query '{query}': {e}")
        return f"Search failed for '{query}'. Please try again or use the browser tool."
