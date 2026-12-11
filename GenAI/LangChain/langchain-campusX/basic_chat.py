from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatMessagePromptTemplate

from dotenv import load_dotenv
load_dotenv()

llm = ChatGoogleGenerativeAI(model='gemini-2.0-flash')

prompt_template = ChatMessagePromptTemplate(template=[('system', """Act as an experienced {domain} with over 20 years of experience""",)])
messages = []
specialist = input("Specialist you want to consult with: ")
chain = prompt_template | llm

while True:
    user_message = input("You: ")

    if user_message == "exit":
        print('Exiting...')
        break
    
    messages.append(('human',user_message))
    response = chain.invoke()
    print("AI: ", response.content)
    messages.append(AIMessage(content=response.content))
    