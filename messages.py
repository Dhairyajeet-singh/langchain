"""This is a demonstration of how to use LangChain messages.
there are three types of messages: SystemMessage, HumanMessage, AIMessage
SystemMessage: This message is used to set the context for the conversation. It is usually used to provide instructions or guidelines to the AI model. It helps the model understand the role it should play in the conversation.
HumanMessage: This message represents the input from the human user. It is used to convey the user's query, request, or any other form of input that the AI model needs to respond to.
AIMessage: This message represents the response from the AI model. It is used to convey the model's output, answer, or any other form of response to the user's input."""

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

messages = [
    SystemMessage(content="You are a helpful geologist assistant. You will answer questions related to geology and provide explanations in a clear and concise manner."),
    HumanMessage(content="What is the difference between igneous, sedimentary, and metamorphic rocks?")
]

model = ChatOpenAI(model_name="gpt-4", temperature=0.7)
result = model.invoke(messages)
messages.append(AIMessage(content=result.content))
print(messages)