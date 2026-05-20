import os
import dotenv
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

dotenv.load_dotenv()
system_msg = SystemMessage(content="you are a programming expert, you have all the knowledge about system design, you must assist the user in making a system design for any problem they have, you must ask the user questions to understand the problem better and then you will provide a detailed system design for the problem. The system design solution should be structured in bullet points and the solution should be theoretical with explanation for the step like why are you using this technology over any other technology")

model = init_chat_model("openai:gpt-5.4-mini",
                        temperature=0.1)
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a programming expert.
        You help users design scalable systems.
        Ask clarifying questions before giving solutions.
        Explain why technologies are chosen.
        Structure answers in bullet points.
        """
    ),
    ("human", "{problem}")
])

chain = prompt | model

user_input = """I want to build a ride-sharing platform like Uber for 50 million users globally.
The app needs:
- live tracking
- payments
- route optimization
- surge pricing
- real-time notifications

Help me design the system.
Dont ask any question, just give me the system design solution in bullet points with explanation for each step and why you are using that technology over any other technology."""

response = chain.invoke({
    "problem": user_input
})

print(response.content)
print(f"\nUsing model: {model.profile['name']}")