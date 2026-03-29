import os
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings


load_dotenv()

persistent_directory = "db/chroma_db"
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "rag_huggingface")
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.2"))


def get_embedding_model():
    """Return HuggingFace embeddings instance."""
    model_name = os.getenv("HF_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    print(f"Using HuggingFace embeddings: {model_name}")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


if not os.path.exists(persistent_directory):
    raise FileNotFoundError(
        f"Vector store not found at {persistent_directory}. Run ingestion.py first."
    )

if not os.getenv("GROQ_API_KEY"):
    raise EnvironmentError(
        "GROQ_API_KEY is not set. Add it to your .env file before running this script."
    )

# Load embeddings and vector store
embedding_model = get_embedding_model()

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_name=COLLECTION_NAME,
    collection_metadata={"hnsw:space": "cosine"},
)

if db._collection.count() == 0:
    raise ValueError(
        f"Collection '{COLLECTION_NAME}' is empty. Run ingestion.py first."
    )

# Search for relevant documents
query = "What was NVIDIA's first graphics accelerator called?"

results = db.similarity_search_with_relevance_scores(query, k=6)
relevant_docs = [(doc, score) for doc, score in results if score >= MIN_RELEVANCE]
if not relevant_docs:
    relevant_docs = results[:3]

print(f"User Query: {query}")
print("--- Context ---")
for i, (doc, score) in enumerate(relevant_docs, 1):
    source = doc.metadata.get("source", "unknown")
    print(
        f"Document {i} (relevance={score:.3f}, source={source}):\n{doc.page_content}\n"
    )


# Combine the query and relevant document contents
combined_input = f"""Based on the following documents, answer this question: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc, _ in relevant_docs])}

Requirements:
- Use only the provided documents.
- If the answer is missing or uncertain, say you do not have enough information.
- Keep the answer concise and factual.
"""

model_name = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
model = ChatGroq(model=model_name, temperature=0)

messages = [
    SystemMessage(content="You are a precise retrieval-augmented assistant."),
    HumanMessage(content=combined_input),
]

result = model.invoke(messages)

print("\n--- Generated Response ---")
print("Content only:")
print(result.content)