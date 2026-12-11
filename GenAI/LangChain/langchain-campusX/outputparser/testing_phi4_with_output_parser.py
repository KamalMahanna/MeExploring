from langchain_core.prompts import PromptTemplate
from langchain_ollama.llms import OllamaLLM
from langchain_core.output_parsers import StrOutputParser

model = OllamaLLM(model="phi4-mini:latest")
parser = StrOutputParser()
prompt1 = PromptTemplate(template ="""what is 2 + {question}""",
                        input_variables=["question"])
prompt2 = PromptTemplate(template = """add 5 with {the_topic}""",
                        input_variables=["the_topic"])

chain = prompt1 | model | parser | prompt2 | model | parser

answer = chain.invoke({"question": input('a number: ')})
print(answer)
