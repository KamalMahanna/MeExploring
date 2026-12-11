from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 51},
)

chat_model = ChatHuggingFace(llm=llm)

response = chat_model.invoke("Which is the first model based on transformers")
print(response.content)