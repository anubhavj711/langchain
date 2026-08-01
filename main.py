from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field
from typing import List

class Source(BaseModel):
    """Schema for a source used by the agent"""
    url:str = Field(description="URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer:str = Field(description="Agent's answer to the query")
    sources:List[Source] = Field(default_factory=list, description="List of source used to generate the answer")

def main():
    print("Hello from langchain-code!")
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    tools = [TavilySearch()]
    agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

    result = agent.invoke({"messages": HumanMessage(content="What is the weather in Bahamas?")})
    print(f"result from the agent: {result}")

if __name__ == "__main__":
    main()
