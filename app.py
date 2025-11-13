from fastapi import FastAPI, Request, Form, Response
from fastapi.templating import Jinja2Templates
from fastapi.encoders import jsonable_encoder
import uvicorn
from fastapi import FastAPI
import json
import os
from dotenv import load_dotenv
from hybrid_system import get_hybrid_result as get_result

#loading the environment variable
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
os.environ['PINECONE_API_KEY'] = PINECONE_API_KEY
print("Import Successfully")

#creating the app
app = FastAPI()

# Configure templates
templates = Jinja2Templates(directory="templates")

#creating the routes with bind functions
@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})
    
@app.post("/get_answer")
async def get_answer(request: Request, question: str = Form(...)):
    print(f"\n🔍 USER QUERY: {question}")

    result = get_result(question)

    # Print response details to terminal
    method = result.get('method', 'unknown')
    print(f"📊 METHOD USED: {method}")

    if 'colleges' in result:
        print(f"✅ FOUND COLLEGES: {result['total_available']} colleges")
        print(f"   Filters: {result.get('filters_applied', 'None')}")
    elif 'answer' in result:
        print(f"💬 RESPONSE: {result['answer'][:200]}{'...' if len(result['answer']) > 200 else ''}")
    elif 'error' in result:
        print(f"❌ ERROR: {result['error']}")

    print("-" * 80)

    response_data = jsonable_encoder(result)
    res = Response(content=json.dumps(response_data), media_type="application/json")
    return res
    
if __name__ == "__main__":
    uvicorn.run("app:app",host="0.0.0.0",port=8000,reload=True)