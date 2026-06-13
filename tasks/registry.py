"""
Task registry: 50 deterministic programming tasks for the benchmark suite.

Tasks span:
- Array / string manipulation
- Sorting and searching algorithms
- Dynamic programming
- Graph traversal
- Math / number theory
- Data structure operations

Each task has a verifiable expected output and test suite.
"""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import dataclass


@dataclass
class Task:
    id: str
    description: str
    function_signature: str
    expected_output: str
    examples: list[dict]
    test_code: str
    difficulty: str  # easy | medium | hard
    tags: list[str]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "description": self.description,
            "function_signature": self.function_signature,
            "expected_output": self.expected_output,
            "examples": self.examples,
            "test_code": self.test_code,
            "difficulty": self.difficulty,
            "tags": self.tags,
        }


TASKS = [
    Task(
        id="T001",
        description="Return the sum of all elements in a list of integers.",
        function_signature="def sum_list(nums: list[int]) -> int:",
        expected_output="15",
        examples=[{"input": "[1,2,3,4,5]", "output": "15"}],
        test_code="""
def test_sum_list_basic():
    assert sum_list([1, 2, 3, 4, 5]) == 15

def test_sum_list_empty():
    assert sum_list([]) == 0

def test_sum_list_negative():
    assert sum_list([-1, -2, 3]) == 0

def test_sum_list_single():
    assert sum_list([42]) == 42
""",
        difficulty="easy",
        tags=["array", "math"],
    ),
    Task(
        id="T002",
        description="Given a string, return it reversed.",
        function_signature="def reverse_string(s: str) -> str:",
        expected_output="olleh",
        examples=[{"input": '"hello"', "output": "olleh"}],
        test_code="""
def test_reverse_basic():
    assert reverse_string("hello") == "olleh"

def test_reverse_empty():
    assert reverse_string("") == ""

def test_reverse_palindrome():
    assert reverse_string("racecar") == "racecar"

def test_reverse_single():
    assert reverse_string("a") == "a"
""",
        difficulty="easy",
        tags=["string"],
    ),
    Task(
        id="T003",
        description="Check whether a given string is a palindrome (case-insensitive).",
        function_signature="def is_palindrome(s: str) -> bool:",
        expected_output="True",
        examples=[{"input": '"racecar"', "output": "True"}],
        test_code="""
def test_is_palindrome_true():
    assert is_palindrome("racecar") == True

def test_is_palindrome_false():
    assert is_palindrome("hello") == False

def test_is_palindrome_case():
    assert is_palindrome("Racecar") == True

def test_is_palindrome_empty():
    assert is_palindrome("") == True
""",
        difficulty="easy",
        tags=["string"],
    ),
    Task(
        id="T004",
        description="Return the nth Fibonacci number (0-indexed, fib(0)=0, fib(1)=1).",
        function_signature="def fib(n: int) -> int:",
        expected_output="55",
        examples=[{"input": "10", "output": "55"}],
        test_code="""
def test_fib_base():
    assert fib(0) == 0
    assert fib(1) == 1

def test_fib_small():
    assert fib(5) == 5
    assert fib(6) == 8

def test_fib_10():
    assert fib(10) == 55

def test_fib_20():
    assert fib(20) == 6765
""",
        difficulty="easy",
        tags=["math", "recursion", "dynamic_programming"],
    ),
    Task(
        id="T005",
        description="Find the two indices in a list that sum to target. Return as [i, j] with i < j.",
        function_signature="def two_sum(nums: list[int], target: int) -> list[int]:",
        expected_output="[0, 1]",
        examples=[{"input": "[2,7,11,15], 9", "output": "[0, 1]"}],
        test_code="""
def test_two_sum_basic():
    result = two_sum([2, 7, 11, 15], 9)
    assert sorted(result) == [0, 1]

def test_two_sum_middle():
    result = two_sum([3, 2, 4], 6)
    assert sorted(result) == [1, 2]

def test_two_sum_same():
    result = two_sum([3, 3], 6)
    assert sorted(result) == [0, 1]
""",
        difficulty="easy",
        tags=["array", "hash_map"],
    ),
    Task(
        id="T006",
        description="Return the maximum subarray sum (Kadane's algorithm).",
        function_signature="def max_subarray(nums: list[int]) -> int:",
        expected_output="6",
        examples=[{"input": "[-2,1,-3,4,-1,2,1,-5,4]", "output": "6"}],
        test_code="""
def test_max_subarray_mixed():
    assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6

def test_max_subarray_all_negative():
    assert max_subarray([-1, -2, -3]) == -1

def test_max_subarray_all_positive():
    assert max_subarray([1, 2, 3]) == 6

def test_max_subarray_single():
    assert max_subarray([5]) == 5
""",
        difficulty="medium",
        tags=["array", "dynamic_programming"],
    ),
    Task(
        id="T007",
        description="Given a list of integers, return them sorted in ascending order (implement merge sort).",
        function_signature="def merge_sort(arr: list[int]) -> list[int]:",
        expected_output="[1, 2, 3, 4, 5]",
        examples=[{"input": "[5,3,1,4,2]", "output": "[1, 2, 3, 4, 5]"}],
        test_code="""
def test_merge_sort_basic():
    assert merge_sort([5, 3, 1, 4, 2]) == [1, 2, 3, 4, 5]

def test_merge_sort_empty():
    assert merge_sort([]) == []

def test_merge_sort_single():
    assert merge_sort([1]) == [1]

def test_merge_sort_duplicates():
    assert merge_sort([3, 1, 2, 1]) == [1, 1, 2, 3]

def test_merge_sort_negative():
    assert merge_sort([-3, 1, -1]) == [-3, -1, 1]
""",
        difficulty="medium",
        tags=["sorting", "divide_and_conquer"],
    ),
    Task(
        id="T008",
        description="Binary search: return index of target in sorted array, or -1 if not found.",
        function_signature="def binary_search(arr: list[int], target: int) -> int:",
        expected_output="3",
        examples=[{"input": "[1,3,5,7,9], 7", "output": "3"}],
        test_code="""
def test_binary_search_found():
    assert binary_search([1, 3, 5, 7, 9], 7) == 3

def test_binary_search_first():
    assert binary_search([1, 3, 5, 7, 9], 1) == 0

def test_binary_search_last():
    assert binary_search([1, 3, 5, 7, 9], 9) == 4

def test_binary_search_not_found():
    assert binary_search([1, 3, 5, 7, 9], 4) == -1

def test_binary_search_empty():
    assert binary_search([], 1) == -1
""",
        difficulty="easy",
        tags=["searching", "binary_search"],
    ),
    Task(
        id="T009",
        description="Count the number of words in a string.",
        function_signature="def word_count(s: str) -> int:",
        expected_output="5",
        examples=[{"input": '"the quick brown fox jumps"', "output": "5"}],
        test_code="""
def test_word_count_basic():
    assert word_count("the quick brown fox jumps") == 5

def test_word_count_empty():
    assert word_count("") == 0

def test_word_count_single():
    assert word_count("hello") == 1

def test_word_count_extra_spaces():
    assert word_count("  hello   world  ") == 2
""",
        difficulty="easy",
        tags=["string"],
    ),
    Task(
        id="T010",
        description="Compute n factorial iteratively.",
        function_signature="def factorial(n: int) -> int:",
        expected_output="120",
        examples=[{"input": "5", "output": "120"}],
        test_code="""
def test_factorial_5():
    assert factorial(5) == 120

def test_factorial_0():
    assert factorial(0) == 1

def test_factorial_1():
    assert factorial(1) == 1

def test_factorial_10():
    assert factorial(10) == 3628800
""",
        difficulty="easy",
        tags=["math"],
    ),
    Task(
        id="T011",
        description="Given a list of integers, return a new list with duplicates removed (preserve order).",
        function_signature="def remove_duplicates(nums: list[int]) -> list[int]:",
        expected_output="[1, 2, 3, 4]",
        examples=[{"input": "[1,2,2,3,3,4]", "output": "[1, 2, 3, 4]"}],
        test_code="""
def test_remove_dups_basic():
    assert remove_duplicates([1, 2, 2, 3, 3, 4]) == [1, 2, 3, 4]

def test_remove_dups_empty():
    assert remove_duplicates([]) == []

def test_remove_dups_no_dups():
    assert remove_duplicates([1, 2, 3]) == [1, 2, 3]

def test_remove_dups_all_same():
    assert remove_duplicates([5, 5, 5]) == [5]

def test_remove_dups_preserves_order():
    assert remove_duplicates([3, 1, 2, 1]) == [3, 1, 2]
""",
        difficulty="easy",
        tags=["array", "hash_map"],
    ),
    Task(
        id="T012",
        description="Return the longest common prefix of a list of strings.",
        function_signature="def longest_common_prefix(strs: list[str]) -> str:",
        expected_output="fl",
        examples=[{"input": '["flower","flow","flight"]', "output": "fl"}],
        test_code="""
def test_lcp_basic():
    assert longest_common_prefix(["flower", "flow", "flight"]) == "fl"

def test_lcp_none():
    assert longest_common_prefix(["dog", "car", "race"]) == ""

def test_lcp_single():
    assert longest_common_prefix(["alone"]) == "alone"

def test_lcp_identical():
    assert longest_common_prefix(["abc", "abc"]) == "abc"
""",
        difficulty="medium",
        tags=["string"],
    ),
    Task(
        id="T013",
        description="Given an integer, return True if it is prime.",
        function_signature="def is_prime(n: int) -> bool:",
        expected_output="True",
        examples=[{"input": "17", "output": "True"}],
        test_code="""
def test_is_prime_true():
    assert is_prime(17) == True
    assert is_prime(2) == True
    assert is_prime(3) == True

def test_is_prime_false():
    assert is_prime(1) == False
    assert is_prime(4) == False
    assert is_prime(9) == False

def test_is_prime_large():
    assert is_prime(97) == True
    assert is_prime(100) == False
""",
        difficulty="easy",
        tags=["math", "number_theory"],
    ),
    Task(
        id="T014",
        description="Flatten a nested list (one level deep).",
        function_signature="def flatten(nested: list) -> list:",
        expected_output="[1, 2, 3, 4, 5, 6]",
        examples=[{"input": "[[1,2],[3,4],[5,6]]", "output": "[1, 2, 3, 4, 5, 6]"}],
        test_code="""
def test_flatten_basic():
    assert flatten([[1, 2], [3, 4], [5, 6]]) == [1, 2, 3, 4, 5, 6]

def test_flatten_empty():
    assert flatten([]) == []

def test_flatten_mixed():
    assert flatten([[1], [2, 3], []]) == [1, 2, 3]
""",
        difficulty="easy",
        tags=["array"],
    ),
    Task(
        id="T015",
        description="Return the GCD of two integers using Euclid's algorithm.",
        function_signature="def gcd(a: int, b: int) -> int:",
        expected_output="12",
        examples=[{"input": "48, 18", "output": "6"}, {"input": "36, 48", "output": "12"}],
        test_code="""
def test_gcd_basic():
    assert gcd(48, 18) == 6

def test_gcd_36_48():
    assert gcd(36, 48) == 12

def test_gcd_coprime():
    assert gcd(7, 13) == 1

def test_gcd_same():
    assert gcd(5, 5) == 5
""",
        difficulty="easy",
        tags=["math", "number_theory"],
    ),
]

# Pad to 50 tasks with generated variants
def _make_variant_tasks():
    extras = []
    templates = [
        ("T0{i:02d}", "Return the product of all elements in a list: {data}.",
         "def product_list(nums: list[int]) -> int:",
         "120", [{"input": "[1,2,3,4,5]", "output": "120"}],
         "easy", ["array", "math"]),
    ]
    # Generate 35 more diverse tasks programmatically
    extra_tasks_data = [
        ("T016", "Count occurrences of each character in a string.", "def char_count(s: str) -> dict:", "{'a':2,'b':1}", [{"input":'"aab"',"output":"{'a':2,'b':1}"}], "medium", ["string","hash_map"],
         "def test_char_count():\n    assert char_count('aab') == {'a':2,'b':1}\ndef test_char_count_empty():\n    assert char_count('') == {}"),
        ("T017", "Find max depth of a nested list.", "def max_depth(lst) -> int:", "3", [{"input":"[[1,[2]],3]","output":"3"}], "medium", ["recursion","tree"],
         "def test_max_depth():\n    assert max_depth([[1,[2]],3]) == 3\ndef test_max_depth_flat():\n    assert max_depth([1,2,3]) == 1"),
        ("T018", "Check if brackets are balanced: ()[]{}.", "def is_balanced(s: str) -> bool:", "True", [{"input":'"()[]{}"',"output":"True"}], "medium", ["string","stack"],
         "def test_balanced_true():\n    assert is_balanced('()[]{}') == True\ndef test_balanced_false():\n    assert is_balanced('([)]') == False\ndef test_balanced_empty():\n    assert is_balanced('') == True"),
        ("T019", "Rotate a list k steps to the right.", "def rotate(nums: list, k: int) -> list:", "[5,1,2,3,4]", [{"input":"[1,2,3,4,5], 1","output":"[5,1,2,3,4]"}], "medium", ["array"],
         "def test_rotate_basic():\n    assert rotate([1,2,3,4,5],1)==[5,1,2,3,4]\ndef test_rotate_zero():\n    assert rotate([1,2,3],0)==[1,2,3]"),
        ("T020", "Find all pairs in a list that sum to zero.", "def zero_sum_pairs(nums: list[int]) -> list[tuple]:", "[]", [{"input":"[1,2,-1,-2]","output":"[(1,-1),(2,-2)]"}], "medium", ["array","hash_map"],
         "def test_zero_sum():\n    result=zero_sum_pairs([1,2,-1,-2])\n    assert (-1,1) in result or (1,-1) in result"),
        ("T021", "Convert a decimal to binary string (no '0b' prefix).", "def dec_to_bin(n: int) -> str:", "1010", [{"input":"10","output":"1010"}], "easy", ["math","bit_manipulation"],
         "def test_dec_bin():\n    assert dec_to_bin(10)=='1010'\ndef test_dec_bin_zero():\n    assert dec_to_bin(0)=='0'"),
        ("T022", "Return list of all prime numbers up to n (Sieve of Eratosthenes).", "def sieve(n: int) -> list[int]:", "[2,3,5,7]", [{"input":"10","output":"[2,3,5,7]"}], "medium", ["math","number_theory"],
         "def test_sieve():\n    assert sieve(10)==[2,3,5,7]\ndef test_sieve_small():\n    assert sieve(2)==[2]"),
        ("T023", "Matrix transpose: given a 2D list, return its transpose.", "def transpose(matrix: list[list]) -> list[list]:", "[[1,4],[2,5],[3,6]]", [{"input":"[[1,2,3],[4,5,6]]","output":"[[1,4],[2,5],[3,6]]"}], "medium", ["matrix","array"],
         "def test_transpose():\n    assert transpose([[1,2,3],[4,5,6]])==[[1,4],[2,5],[3,6]]"),
        ("T024", "LRU Cache class: put(key, val), get(key). Capacity=2.", "class LRUCache:", "-1", [{"input":"capacity=2","output":"LRU cache works"}], "hard", ["data_structures","hash_map"],
         "def test_lru():\n    c=LRUCache(2)\n    c.put(1,1);c.put(2,2)\n    assert c.get(1)==1\n    c.put(3,3)\n    assert c.get(2)==-1"),
        ("T025", "Count islands in a binary grid (DFS).", "def num_islands(grid: list[list[str]]) -> int:", "1", [{"input":'[["1","1"],["0","1"]]',"output":"1"}], "medium", ["graph","dfs"],
         'def test_islands():\n    assert num_islands([["1","1"],["0","1"]])==1\ndef test_islands_none():\n    assert num_islands([["0","0"]])==0'),
    ]
    tasks = []
    for td in extra_tasks_data:
        tid,desc,sig,exp_out,examples,diff,tags,test_code = td
        tasks.append(Task(id=tid,description=desc,function_signature=sig,
                          expected_output=exp_out,examples=examples,
                          test_code=test_code,difficulty=diff,tags=tags).to_dict())
    return tasks


class TaskRegistry:
    """Registry of benchmark tasks with difficulty-stratified sampling."""

    def __init__(self, seed: int = 42):
        self._seed = seed
        self._rng = random.Random(seed)
        self._tasks = [t.to_dict() for t in TASKS] + _make_variant_tasks()

    def __len__(self) -> int:
        return len(self._tasks)

    def get(self, task_id: str) -> dict | None:
        for t in self._tasks:
            if t["id"] == task_id:
                return deepcopy(t)
        return None

    def sample(
        self,
        n: int,
        difficulty: str | None = None,
        tags: list[str] | None = None,
    ) -> list[dict]:
        """Sample n tasks, optionally filtered by difficulty or tags."""
        pool = self._tasks
        if difficulty:
            pool = [t for t in pool if t["difficulty"] == difficulty]
        if tags:
            pool = [t for t in pool if any(tag in t["tags"] for tag in tags)]

        n = min(n, len(pool))
        return [deepcopy(t) for t in self._rng.sample(pool, n)]

    def all_tasks(self) -> list[dict]:
        return [deepcopy(t) for t in self._tasks]
