from src.vector_store import FaissVectorStore
from src.search import RAGSearch

if __name__=="__main__":
    rag_search=RAGSearch()
    query="What is the weather in Delhi?"
    summary=rag_search.rag_simple(query,top_k=5)
    print("Summary:",summary)