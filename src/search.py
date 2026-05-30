import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()
groq_api_key=os.getenv("GROQ_API_KEY")
from src.vector_store import FaissVectorStore

class RAGSearch:
    def __init__(self,persist_dir: str="faiss_store",embedding_model:str="all-MiniLM-L6-v2",top_k:int=5):
        self.vector_store=FaissVectorStore(persist_dir,embedding_model)
        faiss_path=os.path.join(persist_dir,"faiss.index")
        meta_path=os.path.join(persist_dir,"metadata.pkl")
        if not(os.path.exists(faiss_path) and os.path.exists(meta_path)):
           from src.data_loader import load_docs
           docs=load_docs("data")
           self.vector_store.build_from_docs(docs)
        else:
            self.vector_store.load()
        self.embedding_model=embedding_model
        self.llm=ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.1,max_tokens=1024,groq_api_key=groq_api_key)

    def rag_simple(self,query:str,top_k:int=5)->str:
        res=self.vector_store.query(query,top_k=top_k)
        texts=[r["metadata"].get("text") for r in res if r["metadata"]]
        context="\n\n".join(texts)
        if not context:
            return "No relevant information found."
        prompt=f"Use the following context to answer the question:\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
        response=self.llm.invoke(prompt)
        return response.content