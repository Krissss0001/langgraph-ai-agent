import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent

# Load environment variables
load_dotenv()

# FastAPI app
app = FastAPI(title="LangGraph AI Agent")

# Request Model
class RequestState(BaseModel):
    model_name: str
    model_provider: str
    system_prompt: str
    message: str
    allow_search: bool

# LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,
    api_key=os.getenv("GROQ_API_KEY")
)

# Tavily Search Tool
search_tool = TavilySearch(
    max_results=5,
    tavily_api_key=os.getenv("TAVILY_API_KEY")
)

# Agent
agent = create_react_agent(
    model=llm,
    tools=[search_tool]
)

ALLOWED_MODELS = [
    "llama-3.3-70b-versatile"
]

@app.get("/")
def home():
    return {
        "status": "running",
        "message": "LangGraph AI Agent API"
    }

@app.post("/chat")
def chat_endpoint(request: RequestState):

    if request.model_name not in ALLOWED_MODELS:
        return {
            "success": False,
            "error": "Model not allowed"
        }

    try:
        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": request.system_prompt
                    },
                    {
                        "role": "user",
                        "content": request.message
                    }
                ]
            }
        )

        return {
            "success": True,
            "response": result["messages"][-1].content
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }