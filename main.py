from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from tavily import TavilyClient
from langchain_tavily import TavilySearch

tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches over the internet
    Args:
        query: the query to search for
    Returns:
        The search result
    """
    print(f"Searching for {query}")
    tavily_response = tavily.search(query=query)
    return tavily_response['results'][0]['content']

def main():
    print("Hello from langchain-code!")
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    tools = [TavilySearch()]
    agent = create_agent(model=llm, tools=tools)

    result = agent.invoke({"messages": HumanMessage(content="What is the weather in Bahamas?")})
    print(f"result from the agent: {result}")

if __name__ == "__main__":
    main()
