import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",  # ✅ free-tier model
    google_api_key=os.environ["GOOGLE_API_KEY"]
)

@traceable
def rag(question: str):
    system_message = "Answer the question using the information: Harrison worked at Kensho."
    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=question),
    ]
    response = model.invoke(messages)
    return response.content

if __name__ == "__main__":
    print(rag("Where did Harrison work?"))
