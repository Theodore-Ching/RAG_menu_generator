import numpy as np
import pandas as pd
import random
import os, json, time, ast, pickle
from paths import DATA_DIR, KB_DIR, BM25_PATH, CORPUS_PATH
from retrieval import retrieve_top_k

# ------------------------------------------------------------------------------------------------------------------------------------------------------
# Groq client setup
# ------------------------------------------------------------------------------------------------------------------------------------------------------

try:
    from groq import Groq
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'groq', '-q'])
    from groq import Groq

import os, json, re

from dotenv import load_dotenv
load_dotenv()  # loads .env from the current directory

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
assert GROQ_API_KEY, (
    "GROQ_API_KEY environment variable is not set.\n"
    "Get a free key at https://console.groq.com, then run:\n"
    "  import os; os.environ['GROQ_API_KEY'] = 'gsk_...'"
)

client    = Groq(api_key=GROQ_API_KEY)
LLM_MODEL = "openai/gpt-oss-120b"

print(f"Groq client ready. Model: {LLM_MODEL}")


# ------------------------------------------------------------------------------------------------------------------------------------------------------
# query rewriting
# ------------------------------------------------------------------------------------------------------------------------------------------------------

# instead of sending the raw natural-language request directly to BM25, we first ask the LLM to decompose it into 3 focused keyword search strings

_REWRITE_SYSTEM = (
    "You are a recipe search assistant. Your job is to decompose a menu request "
    "into focused keyword search strings for a recipe database. "
    "Respond ONLY with a valid JSON array of exactly 3 strings."
)

_REWRITE_FEW_SHOT = """
Examples:

Request: "3-course Italian dinner for a party"
Output: ["Italian soup antipasto starter", "Italian pasta main course spaghetti", "Italian tiramisu dessert cake"]

Request: "Suggest a 3-course dinner menu: a soup starter, a chicken main dish, and a cake for dessert."
Output: ["soup starter broth vegetable", "chicken main course roast baked", "cake dessert chocolate vanilla"]

Request: "Create a low-fat, vegetarian 3-course dinner (soup, main, dessert). Avoid using cheese or cream."
Output: ["vegetable soup low-fat starter", "vegetarian main lentil tofu stir-fry", "fruit sorbet low-fat dessert"]
"""

def rewrite_queries_for_courses(user_request: str) -> list:
    """
    Use the LLM to decompose a menu request into 3 focused BM25 search strings.
    Returns a list of 3 strings: [starter_query, main_query, dessert_query].
    Falls back to naive keyword extraction if the LLM response cannot be parsed.
    """
    prompt = (
        f"{_REWRITE_FEW_SHOT}\n"
        f"Request: \"{user_request}\"\n"
        "Output:"
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system",  "content": _REWRITE_SYSTEM},
            {"role": "user",    "content": prompt},
        ],
        temperature=0.2,
        max_tokens=500,
    )
    raw = response.choices[0].message.content.strip()

    # parse JSON array from response
    try:
        # find first [...] block in case the model adds extra text
        match = re.search(r'\[.*?\]', raw, re.DOTALL)
        queries = json.loads(match.group(0) if match else raw)
        assert isinstance(queries, list) and len(queries) == 3
        return [str(q) for q in queries]
    except Exception:
        # fallback: return the raw request split into 3 identical queries
        print(f"  [warn] Could not parse LLM rewrite, using raw query. LLM said: {raw!r}")
        return [user_request] * 3

# quick test
test_q = "Plan a 3-course Italian dinner (starter, pasta main, dessert) for a dinner party."
rewritten = rewrite_queries_for_courses(test_q)
courses = ["Starter", "Main", "Dessert"]
print("Query rewriting test:")
for course, q in zip(courses, rewritten):
    print(f"  {course:8s}: {q}")

# ------------------------------------------------------------------------------------------------------------------------------------------------------
# multi-course retrieval + prompt construction + menu generation
# ------------------------------------------------------------------------------------------------------------------------------------------------------

_COURSE_NAMES = ["Starter", "Main Course", "Dessert"]

def retrieve_for_menu(course_queries: list, k: int = 5) -> dict:
    """
    Run retrieve_top_k for each of the 3 course queries.
    Returns a dict: {"Starter": df, "Main Course": df, "Dessert": df}
    """
    return {
        course: retrieve_top_k(query, k=k)
        for course, query in zip(_COURSE_NAMES, course_queries)
    }


def _format_recipes_for_prompt(df: pd.DataFrame, max_recipes: int = 3) -> str:
    """Format top-N retrieved recipes as a compact text block for the LLM prompt."""
    lines = []
    for i, row in df.head(max_recipes).iterrows():
        try:
            ingredients = ", ".join(ast.literal_eval(row["Ingredients"]))[:200]
        except Exception:
            ingredients = str(row["Ingredients"])[:200]
        try:
            steps = " ".join(ast.literal_eval(row["Recipe"]))[:300]
        except Exception:
            steps = str(row["Recipe"])[:300]
        lines.append(
            f'  • "{row["Title"]}"\n'
            f'    ingredients: {ingredients}\n'
            f'    steps: {steps}'
        )
    return "\n".join(lines)


def build_menu_prompt(user_request: str, retrieved: dict) -> str:
    """Build the RAG prompt for menu generation."""
    starter_text  = _format_recipes_for_prompt(retrieved["Starter"])
    main_text     = _format_recipes_for_prompt(retrieved["Main Course"])
    dessert_text  = _format_recipes_for_prompt(retrieved["Dessert"])
    return f"""\
The user has requested:
"{user_request}"

Here are relevant recipes retrieved from a cookbook database for each course:

STARTER OPTIONS:
{starter_text}

MAIN COURSE OPTIONS:
{main_text}

DESSERT OPTIONS:
{dessert_text}

Design a 3-course dinner menu. For EACH course you MUST provide:
1. Title: a name for the dish (inspired by one of the retrieved recipes above).
2. Description: 1-2 sentences describing the dish and citing the source recipe, e.g. (inspired by: "Recipe Title"). Explicitly acknowledge any dietary or cultural constraint from the request and explain why this dish satisfies it.
3. Recipe Steps: 4-7 concise numbered steps to prepare the dish, based on the retrieved recipe steps above.

If a constraint cannot be fully met by the retrieved options, state this clearly in the Description.

Menu:"""


_GENERATION_SYSTEM = (
    "You are a professional chef and menu designer. "
    "Generate structured dinner menus based on the retrieved recipes provided. "
    "For each course include a title, a short description citing the source recipe, ingredient list, and numbered recipe steps."
    "Always acknowledge all dietary and cultural constraints."
)


def generate_menu(user_request: str, k: int = 5) -> dict:
    """
    Full RAG pipeline:
      1. Rewrite: LLM decomposes request into 3 course-specific BM25 queries
      2. Retrieve: BM25 top-k per course
      3. Prompt: build RAG prompt with retrieved recipes as context
      4. Generate: Groq LLM produces structured menu with title, description, and recipe steps
    Returns a dict with keys: 'course_queries', 'retrieved', 'prompt', 'menu_text'
    """
    course_queries = rewrite_queries_for_courses(user_request)

    # STEP 1 - retrieval
    retrieved = retrieve_for_menu(course_queries, k=k)

    # STEP 2 - prompt construction
    prompt = build_menu_prompt(user_request, retrieved)

    # STEP 3 - generation
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": _GENERATION_SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.7,
        max_tokens=3000,
    )
    menu_text = response.choices[0].message.content.strip()

    # print(menu_text)  # for debugging

    return {
        "user_request":   user_request,
        "course_queries": course_queries,
        "retrieved":      retrieved,
        "prompt":         prompt,
        "menu_text":      menu_text,
    }


def display_menu_result(result: dict) -> None:
    """Pretty-print a generate_menu result."""
    print(f"{'═'*120}")
    print(f"REQUEST: {result['user_request']}")
    print(f"{'═'*120}", end='')

    print("\nQuery rewriting:")
    for course, q in zip(_COURSE_NAMES, result["course_queries"]):
        print(f"  {course:12s}: {q}")

    print("\nTop retrieved recipe per course:")
    for course in _COURSE_NAMES:
        row = result["retrieved"][course].iloc[0]
        try:
            ingredients = ", ".join(ast.literal_eval(row["Ingredients"]))[:120]
        except Exception:
            ingredients = str(row["Ingredients"])[:120]
        print(f"  {course:12s}: {row['Title']}")
        print(f"  {'':12s}  ingredients: {ingredients}")

    print('\n' + '-' * 120)
    print("GENERATED MENU")
    print(result["menu_text"])
    print('-' * 120 + '\n')

print("RAG pipeline functions defined.")

# ------------------------------------------------------------------------------------------------------------------------------------------------------
# demonstration queries
# ------------------------------------------------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    demo_requests = {
        "Level 1 - Simple":
            "Suggest a 3-course dinner menu: a soup starter, a chicken main dish, and a cake for dessert.",
        "Level 2 - Intermediate":
            "Plan a 3-course Italian dinner (starter, pasta main, dessert) for a dinner party.",
        "Level 3 - Hard":
            "Create a low-fat, vegetarian 3-course dinner (soup, main, dessert). Avoid using cheese or cream.",
        "Level 4 - ????":
                "Create a Chinese 5-course dinner (soup, appetizer, main, side dish, dessert).",
    }

    menus = {}
    for level, request in demo_requests.items():
        print(f"{level.upper()}")
        menus[level] = generate_menu(request)
        display_menu_result(menus[level])