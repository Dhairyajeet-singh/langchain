from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

model = ChatOpenAI(model_name="gpt-4", temperature=1.5) #temp 0 will have no creativeness but a fixed output, the result would be same whenever it's run
#temp > 0 would result in model giving creative outputs, the higher the temp, the more creative the output would be
#general range of temp is 0-2 although it can be set to any value, but the higher the value, the more random the output would be
result = model.invoke("Write a 5 line poem about the beauty of nature.")
print(result.content)