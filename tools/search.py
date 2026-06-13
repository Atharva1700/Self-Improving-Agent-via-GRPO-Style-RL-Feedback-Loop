"""
SearchTool: provides agents with access to documentation and Q&A search.
Uses a mock implementation for training (to avoid external API calls)
with a real DuckDuckGo fallback when ENABLE_LIVE_SEARCH=1.
"""

from __future__ import annotations

import os
import logging

logger = logging.getLogger(__name__)

# Curated mock knowledge base for common programming patterns
MOCK_KNOWLEDGE_BASE = {
    "binary search": (
        "Binary search runs in O(log n). Standard Python implementation:\n"
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr)-1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target: return mid\n"
        "        elif arr[mid] < target: lo = mid + 1\n"
        "        else: hi = mid - 1\n"
        "    return -1"
    ),
    "fibonacci": (
        "Fibonacci with memoisation:\n"
        "from functools import lru_cache\n"
        "@lru_cache(maxsize=None)\n"
        "def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)"
    ),
    "two sum": (
        "Two sum O(n) with hash map:\n"
        "def two_sum(nums, target):\n"
        "    seen = {}\n"
        "    for i, n in enumerate(nums):\n"
        "        if target - n in seen: return [seen[target - n], i]\n"
        "        seen[n] = i"
    ),
    "merge sort": (
        "Merge sort O(n log n):\n"
        "def merge_sort(arr):\n"
        "    if len(arr) <= 1: return arr\n"
        "    mid = len(arr) // 2\n"
        "    left = merge_sort(arr[:mid])\n"
        "    right = merge_sort(arr[mid:])\n"
        "    return merge(left, right)"
    ),
    "linked list": (
        "Python linked list node:\n"
        "class ListNode:\n"
        "    def __init__(self, val=0, next=None):\n"
        "        self.val = val\n"
        "        self.next = next"
    ),
    "dynamic programming": (
        "DP pattern — bottom-up tabulation:\n"
        "1. Define dp[i] as the answer for subproblem i\n"
        "2. Set base cases\n"
        "3. Fill table in order\n"
        "4. Return dp[n]\n"
        "Common: knapsack, LCS, edit distance, coin change."
    ),
    "graph bfs": (
        "BFS with collections.deque:\n"
        "from collections import deque\n"
        "def bfs(graph, start):\n"
        "    visited, queue = {start}, deque([start])\n"
        "    while queue:\n"
        "        node = queue.popleft()\n"
        "        for nb in graph[node]:\n"
        "            if nb not in visited:\n"
        "                visited.add(nb); queue.append(nb)"
    ),
    "sorting": (
        "Python sort is Timsort O(n log n). Use sorted() for new list, "
        ".sort() for in-place. Custom key: sorted(lst, key=lambda x: x[1]). "
        "Reverse: sorted(lst, reverse=True)."
    ),
    "string manipulation": (
        "Useful Python string methods: str.split(), str.join(), str.strip(), "
        "str.replace(), str.find(), str.count(), str.startswith(), str.endswith(). "
        "f-strings for formatting: f'{value:.2f}'"
    ),
    "recursion": (
        "Recursion tips: always define base case first. Use sys.setrecursionlimit() "
        "for deep recursion. Consider converting to iterative with explicit stack "
        "for very deep problems. Memoize with @lru_cache."
    ),
}


class SearchTool:
    """
    Search tool for agent use during rollouts.
    Falls back to curated mock KB during training to avoid rate limits.
    """

    def __init__(self, use_live: bool | None = None):
        if use_live is None:
            use_live = os.getenv("ENABLE_LIVE_SEARCH", "0") == "1"
        self.use_live = use_live

    def search(self, query: str, max_results: int = 3) -> dict:
        """
        Search for programming knowledge.

        Returns:
            {"results": list[{"title": str, "snippet": str}], "source": str}
        """
        if self.use_live:
            return self._live_search(query, max_results)
        return self._mock_search(query, max_results)

    def _mock_search(self, query: str, max_results: int) -> dict:
        """Keyword match against curated knowledge base."""
        query_lower = query.lower()
        results = []

        for key, content in MOCK_KNOWLEDGE_BASE.items():
            if any(word in query_lower for word in key.split()):
                results.append({
                    "title": f"Algorithm: {key.title()}",
                    "snippet": content,
                    "relevance": sum(
                        word in query_lower for word in key.split()
                    ) / len(key.split()),
                })

        results.sort(key=lambda r: r["relevance"], reverse=True)
        results = results[:max_results]

        if not results:
            results = [{
                "title": "No direct match found",
                "snippet": (
                    "Try searching for: binary search, fibonacci, two sum, "
                    "merge sort, dynamic programming, BFS, sorting, recursion."
                ),
            }]

        return {"results": results, "source": "mock_kb", "query": query}

    def _live_search(self, query: str, max_results: int) -> dict:
        """Live DuckDuckGo search (requires duckduckgo-search package)."""
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                raw = list(ddgs.text(query, max_results=max_results))
            results = [
                {"title": r.get("title", ""), "snippet": r.get("body", "")}
                for r in raw
            ]
            return {"results": results, "source": "duckduckgo", "query": query}
        except Exception as e:
            logger.warning(f"Live search failed: {e}, falling back to mock")
            return self._mock_search(query, max_results)
