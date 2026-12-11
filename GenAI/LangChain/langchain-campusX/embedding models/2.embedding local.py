from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

# for single senetence
# text = "who are you"
# vector = embedding.embed_query(text)


# for multiple sentences
documents = ["who are you", "what is your name", "where are you from"]
vector = embedding.embed_documents(documents)
print(str(vector) )