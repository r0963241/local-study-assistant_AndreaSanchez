

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode, tools_condition

from tools.deadline_tools import (
    get_upcoming_deadlines,
    initialize_database
)


# 1. Initialize SQLite
initialize_database()


# 2. Connect to Ollama
llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0
)


# 3. Register custom tools
tools = [get_upcoming_deadlines]

# Give the model access to the tools
llm_with_tools = llm.bind_tools(tools)


# 4. Define the assistant node
def assistant(state: MessagesState):

    system_message = SystemMessage(
        content="""
        You are a helpful university study assistant.

        You can answer general study questions.

        If the student asks about assignments, deadlines,
        or upcoming coursework, use the appropriate tool.

        Never invent assignment deadlines.
        Only report deadline information returned by the tool.
        """
    )

    response = llm_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {"messages": [response]}


# 5. Build the LangGraph workflow
builder = StateGraph(MessagesState)

builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

builder.set_entry_point("assistant")

# The model decides whether to call a tool or finish
builder.add_conditional_edges(
    "assistant",
    tools_condition
)

# After a tool runs, return to the assistant
builder.add_edge("tools", "assistant")

agent = builder.compile()


# 6. Run the agent
if __name__ == "__main__":

    print("===== LOCAL STUDY ASSISTANT =====")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ")

        if question.lower() == "exit":
            break

        result = agent.invoke({
            "messages": [HumanMessage(content=question)]
        })

        print("\nAssistant:")
        print(result["messages"][-1].content)
        print()