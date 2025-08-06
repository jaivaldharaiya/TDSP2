# main.py
from fastapi import FastAPI, UploadFile, File, HTTPException
import traceback
from agent import run_agent # <-- Import the agent logic

app = FastAPI(
    title="Data Analyst Agent API",
    description="An API that uses LLMs to source, prepare, analyze, and visualize data."
)

@app.post("/api/", tags=["Data Analysis"])
async def analyze_data(file: UploadFile = File(..., description="A .txt file containing the data analysis task.", alias="question.txt")):
    """
    Accepts a data analysis task and returns the result.
    """
    if file.filename != "question.txt":
        raise HTTPException(status_code=400, detail="Invalid file name. Must be 'question.txt'.")
    if file.content_type != "text/plain":
        raise HTTPException(status_code=400, detail="Invalid file type. Must be 'text/plain'.")

    try:
        task_description_bytes = await file.read()
        task_description = task_description_bytes.decode("utf-8")
        
        # The 3-minute timeout is managed by the client/evaluator.
        # Your focus is making your agent as fast as possible.
        result = run_agent(task_description)
        
        return result
    except Exception as e:
        # Print the full error traceback for debugging
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"An internal server error occurred: {str(e)}")

# To run the app:
# uvicorn main:app --reload