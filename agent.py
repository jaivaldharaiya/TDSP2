# agent.py
import os
import json
import openai
from dotenv import load_dotenv
from tools import scrape_web_page, run_duckdb_query, python_code_interpreter

# --- API Key Setup ---
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")
if not openai.api_key:
    raise ValueError("OPENAI_API_KEY not found. Make sure it's set in your .env file.")

# --- System Prompt ---
SYSTEM_PROMPT = """You are a world-class data analyst agent. Your goal is to use a set of tools to answer the user's request.

You operate in a loop:
1. You analyze the user's request and the current state.
2. You decide which tool to use next. You must choose one of the available tools.
3. You output a single JSON object to call that tool.

Your available tools are:
- `scrape_web_page(url: str)`: Fetches a web page's HTML content.
- `run_duckdb_query(query: str)`: Runs a DuckDB SQL query.
- `python_code_interpreter(code: str)`: Executes Python code to perform data analysis, manipulation, and visualization. Use this for pandas, matplotlib, scipy, etc.
  - The python interpreter has pandas available as `pd`.
  - When you need to create a plot, you must generate a base64 data URI and store it in a variable called `plot_data_uri`.
  - Your final answer, which MUST match the requested format (e.g., a JSON array or a JSON object), must be stored in a variable called `final_answer`.
- `finish(answer: any)`: Call this tool ONLY when you have the final answer and it is stored in the `final_answer` variable from the python interpreter. Pass the final answer as the argument.

TOOL CALLING FORMAT:
You must respond with a single JSON object, nothing else. Example:
{"tool_name": "python_code_interpreter", "parameters": {"code": "df = pd.read_html(scraped_data)[0]\\nprint(df.head())"}}

The 'code' parameter for the python interpreter can be multi-line (use \\n).
Start by breaking down the user's request into a step-by-step plan in your head, then execute the first step.
"""

def run_agent(task_description: str):
    agent_context = {} 
    conversation_history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_description}
    ]

    for _ in range(10): # Max 10 steps
        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=conversation_history,
            response_format={"type": "json_object"}
        )
        
        message = response.choices[0].message
        conversation_history.append(message) # Add assistant's message to history
        
        tool_call_data = json.loads(message.content)
        tool_name = tool_call_data.get("tool_name")
        parameters = tool_call_data.get("parameters", {})

        if tool_name == "finish":
            return parameters.get("answer")

        # --- Tool Execution ---
        if tool_name == "scrape_web_page":
            tool_result = scrape_web_page(**parameters)
            agent_context['scraped_data'] = tool_result
            feedback = f"Scraping successful. Data is now available in the 'scraped_data' variable. Content length: {len(tool_result)}"
        elif tool_name == "run_duckdb_query":
            tool_result = run_duckdb_query(**parameters)
            agent_context['query_result'] = tool_result
            feedback = f"Query executed. Result is in 'query_result' variable:\n{tool_result}"
        elif tool_name == "python_code_interpreter":
            result = python_code_interpreter(code=parameters['code'], context=agent_context)
            if result['status'] == 'success':
                agent_context.update(result['namespace'])
                feedback = "Code executed successfully. Variables have been updated in context."
                if 'final_answer' in agent_context:
                    # If the code produced the final answer, we can finish.
                    return agent_context['final_answer']
            else:
                feedback = f"Error in python code: {result['error']}"
        else:
            feedback = f"Error: Unknown tool '{tool_name}'. Please choose from the available tools."

        # Append the tool's output to the history for the LLM's next turn
        conversation_history.append({"role": "tool", "name": tool_name, "content": feedback})

    return {"error": "Agent failed to complete the task in the allowed number of steps."}