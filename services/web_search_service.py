
# services/web_search_service.py
import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Any
import os

class WebSearchService:
    def __init__(self):
        # You can integrate with various search APIs like Bing, Google Custom Search, etc.
        # For this example, we'll use a simple web scraping approach
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
    
    def search(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """
        Search the web for the given query
        Note: In production, you should use proper search APIs like Google Custom Search or Bing
        """
        try:
            # This is a simplified example. In production, use proper search APIs
            search_url = f"https://duckduckgo.com/html/?q={query}"
            
            response = requests.get(search_url, headers=self.headers, timeout=10)
            if response.status_code != 200:
                return []
            
            soup = BeautifulSoup(response.text, 'html.parser')
            results = []
            
            # Parse DuckDuckGo results (simplified)
            for result in soup.find_all('div', class_='result')[:num_results]:
                title_elem = result.find('a', class_='result__a')
                snippet_elem = result.find('a', class_='result__snippet')
                
                if title_elem and snippet_elem:
                    results.append({
                        'title': title_elem.get_text().strip(),
                        'url': title_elem.get('href', ''),
                        'snippet': snippet_elem.get_text().strip()
                    })
            
            return results
        
        except Exception as e:
            print(f"Search error: {str(e)}")
            return []
    
    def extract_context_from_results(self, search_results: List[Dict[str, Any]]) -> str:
        """Extract and combine context from search results"""
        if not search_results:
            return ""
        
        context_parts = []
        for i, result in enumerate(search_results[:3], 1):
            context_part = f"Source {i}: {result.get('title', '')}\n{result.get('snippet', '')}\n"
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def fetch_webpage_content(self, url: str) -> str:
        """Fetch and extract text content from a webpage"""
        try:
            response = requests.get(url, headers=self.headers, timeout=10)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                
                # Get text content
                text = soup.get_text()
                
                # Clean up the text
                lines = (line.strip() for line in text.splitlines())
                chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                text = ' '.join(chunk for chunk in chunks if chunk)
                
                return text[:2000]  # Limit to first 2000 characters
        except Exception as e:
            print(f"Error fetching webpage content: {str(e)}")
        
        return ""
