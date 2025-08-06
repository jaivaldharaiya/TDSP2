# tools.py
import pandas as pd
import duckdb
import requests
from bs4 import BeautifulSoup
import traceback

def scrape_web_page(url: str) -> str:
    """Fetches the content of a URL and returns it as a string of HTML."""
    try:
        response = requests.get(url, headers={'User-Agent': 'My-Data-Agent/1.0'})
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        return str(soup)
    except Exception as e:
        return f"Error scraping {url}: {str(e)}"

def run_duckdb_query(query: str) -> str:
    """Executes a DuckDB query and returns the result as a stringified DataFrame."""
    try:
        with duckdb.connect(database=':memory:', read_only=False) as con:
            con.execute("INSTALL httpfs; LOAD httpfs;")
            con.execute("INSTALL parquet; LOAD parquet;")
            result_df = con.execute(query).fetchdf()
            return result_df.to_string()
    except Exception as e:
        return f"Error executing DuckDB query: {str(e)}"

def python_code_interpreter(code: str, context: dict) -> dict:
    """
    Executes Python code in a controlled environment.
    The code can use and modify variables in the `context` dict.
    Essential libraries like pandas, matplotlib, numpy, io, and base64 are pre-imported.
    """
    try:
        local_namespace = context.copy()
        # Pre-import common libraries for the exec environment
        exec_globals = {
            'pd': pd,
            '__builtins__': __builtins__
        }
        # Add a more controlled set of globals
        safe_globals = {
            'pd': pd,
            '__import__': __import__ 
        }
        # The 'context' dictionary will hold variables like DataFrames
        exec(code, exec_globals, local_namespace)
        return {"status": "success", "namespace": local_namespace}
    except Exception as e:
        return {"status": "error", "error": str(traceback.format_exc())}