
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

# Connect to your local Ollama model
llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0.3
)

# Send a question
messages = [
    HumanMessage(
        content="You are a university study assistant. Explain what machine learning is in simple terms."
    )
]

# Get the response
response = llm.invoke(messages)

print("\n===== LOCAL STUDY ASSISTANT =====\n")
print(response.content)
