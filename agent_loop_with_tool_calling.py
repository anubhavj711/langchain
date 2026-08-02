from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"

# Tools
@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog"""
    print(f"Getting the price of the product: {product}")
    prices = {
        "laptop": 1300,
        "headphones": 150,
        "keyboard": 90
    }
    return prices.get(product, 0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold"""
    print(f"Getting discount for price: {price} based on discount tier: {discount_tier}")
    discount_percentages = {
        "bronze": 5,
        "silver": 12,
        "gold": 23
    }
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount/100), 2)


# Agent loop
@traceable(name="Langchain agent loop 1")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(model=f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")

    messages = [
        SystemMessage(content="""You are a helpful shopping assistant.
        You have access to a product catalog tool and a discount applier tool."""),
        HumanMessage(content=question)
    ]

    # Agent loop
    for agent_iteration in range(0, MAX_ITERATIONS):
        print(f"\n --- Agent iteration {agent_iteration} ---")
        # Invoke the LLM in a loop
        ai_message = llm_with_tools.invoke(messages)
        tool_calls_from_llm = ai_message.tool_calls

        # If no tool calls, this is the final answer
        if not tool_calls_from_llm:
            return ai_message.content

        # Process only first tool call (since models also support multi-tool calling) - force one tool per iteration

        # Get tool call details decided by LLM
        tool_call = tool_calls_from_llm[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"[Tool selected] {tool_name} with args: {tool_args} and id: {tool_call_id}")

        # Actual invocation of the tool based on the info above
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Invalid tool {tool_name} selected by LLM")

        observation_after_tool_invocation = tool_to_use.invoke(tool_args) # tool_to_use is a langchain tool type, that's why its possible to call "invoke" on it
        print(f"[Tool result] {observation_after_tool_invocation}")

        # append the result of tool invocation along with to previous message history
        messages.append(ai_message)
        messages.append(ToolMessage(
            content=str(observation_after_tool_invocation),
            tool_call_id=tool_call_id
        ))


    print("ERROR: Max iterations reached without a final answer")
    return None

if __name__ == "__main__":
    print("Hello from langchain agent with tool use \n")
    result = run_agent("what is the price of a laptop after applying a gold discount?")
    print(f"result from agent: {result}")