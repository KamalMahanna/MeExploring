from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv
load_dotenv()

from pymongo import MongoClient
client = MongoClient('localhost',27017)
db = client['chat_history_database']
chat_history_table = db['chat_history']

llm  = ChatGoogleGenerativeAI(model='gemini-2.0-flash')

def get_chat_history_from_mongodb():
    chat_history_list = []
    chat_history = chat_history_table.find()
    for i in chat_history:
        chat_history_list.append(i['chats'])
    return chat_history_list

    
domain = input('Desired domain you want to ask question: ')

while (user_question := input("you: ").lower()) != 'exit':
    
    prompt = ChatPromptTemplate([
        ('system','''act as an experienced {domain} expert. 
                    always prvide example for basic to advance level usecase'''),
        MessagesPlaceholder('chat_history'),
        ('human', '{user_question}')
                    ])
    
    chain = prompt | llm
    
    response = chain.invoke({'domain' : domain,
                  'chat_history': get_chat_history_from_mongodb(),
                  'user_question': user_question
                  }).content
    
    print("AI: ", response)
    
    chat_history_table.insert_many([
        {'chats':['human',user_question]},
        {'chats':['ai', response]}
        ])
    
print('Exiting ... ')

    
