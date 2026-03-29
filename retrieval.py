import os
from langchain_chroma import Chroma
from dotenv import load_dotenv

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

# Load embeddings and vector store
embedding_model = get_embedding_model()

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_name=COLLECTION_NAME,
    collection_metadata={"hnsw:space": "cosine"}  
)

if db._collection.count() == 0:
    raise ValueError(
        f"Collection '{COLLECTION_NAME}' is empty. Run ingestion.py for this embedding provider first."
    )

# Search for relevant documents
query = "What was NVIDIA's first graphics accelerator called?"

results = db.similarity_search_with_relevance_scores(query, k=4)
relevant_docs = [(doc, score) for doc, score in results if score >= MIN_RELEVANCE]
if not relevant_docs:
    relevant_docs = results[:3]

print(f"User Query: {query}")
# Display results
print("--- Context ---")
for i, (doc, score) in enumerate(relevant_docs, 1):
    source = doc.metadata.get("source", "unknown")
    print(f"Document {i} (relevance={score:.3f}, source={source}):\n{doc.page_content}\n")


# Synthetic Questions: 

# 1. "What was NVIDIA's first graphics accelerator called?"
# 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
# 3. "What was Microsoft's first hardware product release?"
# 4. "How much did Microsoft pay to acquire GitHub?"
# 5. "In what year did Tesla begin production of the Roadster?"
# 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
# 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
# 8. "What was the original name of Microsoft before it became Microsoft?"