from duckduckgo_search import DDGS
import asyncio

async def web_search(query: str) -> str:
    """
    Perform a web search using DuckDuckGo's free search API and return a concise answer.
    
    Args:
        query (str): The search query to execute.
    
    Returns:
        str: A summarized answer from the search results or an error message if no results are found.
    """
    try:
        async with DDGS() as ddgs:
            # Perform search with a limit of 3 results for brevity
            results = [r async for r in ddgs.text(query, max_results=3)]
        
        if not results:
            return "No relevant information found on the web."
        
        # Combine snippets from results into a concise answer
        answer = " ".join(result.get("body", "") for result in results if result.get("body"))
        return answer[:500] + "..." if len(answer) > 500 else answer
    except Exception as e:
        return f"Error performing web search: {str(e)}"