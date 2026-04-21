# Chapter 13: Vector Databases in Depth

## 🎯 Learning Objectives

- Understand vector database architectures
- Compare major vector databases (Pinecone, Weaviate, Chroma, FAISS)
- Implement production-grade vector search
- Optimize indexing and retrieval performance
- Handle vector database scaling
- Implement hybrid search strategies

---

## 1. Vector Database Fundamentals

### What Are Vector Databases?

Traditional databases store structured data (numbers, strings, dates). Vector databases store **high-dimensional numerical vectors** representing semantic meaning.

**Key Concepts:**
- **Embeddings**: Text → Vector (e.g., "cat" → [0.2, 0.8, ...])
- **Similarity Search**: Find vectors close to a query vector
- **Distance Metrics**: Cosine, Euclidean, Dot Product
- **Indexing**: Algorithms for fast approximate search (HNSW, IVF)

---

## 2. Major Vector Databases Compared

| Database | Type | Best For | Strengths | Weaknesses |
|----------|------|----------|-----------|------------|
| **Pinecone** | Cloud-managed | Production apps | Fully managed, scales automatically | Costs add up, vendor lock-in |
| **Weaviate** | Self-hosted/Cloud | Flexibility | GraphQL API, modules, hybrid search | Complex setup |
| **Chroma** | Embedded/Server | Development | Easy setup, Python-native | Less mature |
| **FAISS** | Library | High performance | Fastest, Facebook-backed | No server, manual management |
| **Qdrant** | Self-hosted/Cloud | Advanced filtering | Rich filtering, good docs | Newer, smaller community |
| **Milvus** | Self-hosted | Large scale | Highly scalable, feature-rich | Complex deployment |

---

## 3. Pinecone (Cloud-Managed)

```python
import pinecone
from langchain.vectorstores import Pinecone
from langchain_openai import OpenAIEmbeddings

# Initialize
pinecone.init(
    api_key="your-api-key",
    environment="us-west1-gcp"
)

# Create index
index_name = "langchain-docs"

if index_name not in pinecone.list_indexes():
    pinecone.create_index(
        name=index_name,
        dimension=1536,  # OpenAI embedding dimension
        metric="cosine"
    )

# Create vectorstore
embeddings = OpenAIEmbeddings()
vectorstore = Pinecone.from_documents(
    documents,
    embeddings,
    index_name=index_name
)

# Search
results = vectorstore.similarity_search("machine learning", k=3)

# With metadata filtering
results = vectorstore.similarity_search(
    "python tutorial",
    k=5,
    filter={"category": "programming", "year": {"$gte": 2023}}
)
```

**Production Features:**
- Automatic scaling
- Built-in monitoring
- Metadata filtering
- Namespaces for multi-tenancy
- Backup and restore

---

## 4. Weaviate (Hybrid Search)

```python
import weaviate
from langchain.vectorstores import Weaviate

# Connect to Weaviate
client = weaviate.Client(url="http://localhost:8080")

# Create vectorstore
vectorstore = Weaviate.from_documents(
    documents,
    embeddings,
    client=client,
    index_name="LangChain",
    text_key="text"
)

# Hybrid search (combines vector + keyword)
results = vectorstore.similarity_search(
    "neural networks tutorial",
    search_type="hybrid",
    k=5,
    alpha=0.5  # 0=keyword only, 1=vector only
)

# With where filter
results = vectorstore.similarity_search(
    "python",
    k=3,
    where_filter={
        "path": ["category"],
        "operator": "Equal",
        "valueString": "programming"
    }
)
```

**Unique Features:**
- GraphQL API
- Built-in vectorization modules
- Hybrid keyword + vector search
- Multi-modal support (text, images)

---

## 5. Chroma (Embedded)

```python
from langchain.vectorstores import Chroma

# Persistent storage
vectorstore = Chroma.from_documents(
    documents,
    embeddings,
    persist_directory="./chroma_db",
    collection_name="my_collection"
)

# Query with metadata filter
results = vectorstore.similarity_search(
    "AI ethics",
    k=5,
    filter={"source": "research_papers"}
)

# MMR (diverse results)
results = vectorstore.max_marginal_relevance_search(
    "machine learning",
    k=5,
    fetch_k=20,
    lambda_mult=0.5
)

# Distance scores
results_with_scores = vectorstore.similarity_search_with_score(
    "deep learning",
    k=3
)

for doc, score in results_with_scores:
    print(f"Score: {score}, Content:  {doc.page_content[:100]}")
```

**Best For:**
- Local development
- Prototyping
- Small to medium datasets

---

## 6. FAISS (High Performance)

```python
from langchain.vectorstores import FAISS
import numpy as np

# Create FAISS index
vectorstore = FAISS.from_documents(documents, embeddings)

# Save index
vectorstore.save_local("faiss_index")

# Load index
loaded_vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings
)

# Add more documents
vectorstore.add_documents([new_doc1, new_doc2])

# Efficient batch search
queries = ["query1", "query2", "query3"]
all_results = []

for query in queries:
    results = vectorstore.similarity_search(query, k=5)
    all_results.append(results)

# Custom FAISS index for performance
import faiss

# Use hierarchical index for large datasets
faiss_index = faiss.IndexHNSWFlat(1536, 32)  # dimension, M

vectorstore = FAISS(
    embedding_function=embeddings,
    index=faiss_index,
    docstore=...,
    index_to_docstore_id=...
)
```

**Performance Optimizations:**
```python
# IndexIVFFlat: Inverted file index
quantizer = faiss.IndexFlatL2(dimension)
index = faiss.IndexIVFFlat(quantizer, dimension, nlist=100)

# IndexHNSWFlat: Graph-based (best quality)
index = faiss.IndexHNSWFlat(dimension, M=32)

# IndexIVFPQ: Product quantization (memory-efficient)
index = faiss.IndexIVFPQ(quantizer, dimension, nlist=100, m=8, bits=8)
```

---

## 7. Hybrid Search Strategies

### Combining Dense + Sparse Retrieval

```python
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers import BM25Retriever

# Dense retrieval (vector-based)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# Sparse retrieval (keyword-based)
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 5

# Ensemble combines both
ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.7, 0.3]  # 70% vector, 30% BM25
)

# Search
results = ensemble_retriever.get_relevant_documents("Python tutorial")
```

### Reranking Retrieved Results

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

base_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

# Compress and rerank with LLM
compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)

# Retrieves 10, compresses to most relevant parts
results = compression_retriever.get_relevant_documents("question")
```

---

## 8. Production Patterns

### Connection Pooling

```python
from contextlib import contextmanager
import threading

class VectorStorePool:
    """Thread-safe connection pool"""
    
    def __init__(self, connection_factory, pool_size=5):
        self.factory = connection_factory
        self.pool = []
        self.lock = threading.Lock()
        
        for _ in range(pool_size):
            self.pool.append(self.factory())
    
    @contextmanager
    def get_connection(self):
        """Get connection from pool"""
        with self.lock:
            if not self.pool:
                conn = self.factory()
            else:
                conn = self.pool.pop()
        
        try:
            yield conn
        finally:
            with self.lock:
                self.pool.append(conn)

# Usage
def create_vectorstore():
    return Chroma(persist_directory="./db", embedding_function=embeddings)

pool = VectorStorePool(create_vectorstore, pool_size=5)

with pool.get_connection() as vs:
    results = vs.similarity_search("query")
```

### Caching Layer

```python
from functools import lru_cache
import hashlib

class CachedVectorStore:
    """Vector store with LRU cache"""
    
    def __init__(self, vectorstore, cache_size=100):
        self.vectorstore = vectorstore
        self.cache_size = cache_size
    
    @lru_cache(maxsize=100)
    def _cached_search(self, query_hash: str, k: int):
        """Cached search"""
        # Can't cache directly, so we use hash
        return None  # Placeholder
    
    def similarity_search(self, query: str, k: int = 4):
        """Search with caching"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        
        # Try cache
        cached = self._cached_search(query_hash, k)
        if cached:
            return cached
        
        # Execute search
        results = self.vectorstore.similarity_search(query, k=k)
        
        # Cache would be stored here
        return results
```

### Monitoring and Metrics

```python
import time
from typing import List

class MonitoredVectorStore:
    """Vector store with metrics"""
    
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.query_count = 0
        self.total_latency = 0.0
        self.error_count = 0
    
    def similarity_search(self, query: str, **kwargs) -> List:
        """Monitored search"""
        self.query_count += 1
        start_time = time.time()
        
        try:
            results = self.vectorstore.similarity_search(query, **kwargs)
            latency = time.time() - start_time
            self.total_latency += latency
            
            # Log metrics
            print(f"Query latency: {latency:.3f}s")
            
            return results
            
        except Exception as e:
            self.error_count += 1
            raise
    
    def get_metrics(self):
        """Return metrics"""
        avg_latency = self.total_latency / self.query_count if self.query_count > 0 else 0
        
        return {
            "total_queries": self.query_count,
            "average_latency": avg_latency,
            "error_count": self.error_count,
            "error_rate": self.error_count / self.query_count if self.query_count > 0 else 0
        }

# Usage
monitored_vs = MonitoredVectorStore(vectorstore)
monitored_vs.similarity_search("test query")
print(monitored_vs.get_metrics())
```

---

## 9. Scaling Strategies

### Partitioning by Namespace

```python
class NamespacedVectorStore:
    """Multiple collections for different data types"""
    
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.namespaces = {}
    
    def get_namespace(self, namespace: str):
        """Get or create namespace"""
        if namespace not in self.namespaces:
            self.namespaces[namespace] = Chroma(
                collection_name=namespace,
                embedding_function=self.embeddings
            )
        return self.namespaces[namespace]
    
    def add_documents(self, namespace: str, documents):
        """Add to specific namespace"""
        vs = self.get_namespace(namespace)
        vs.add_documents(documents)
    
    def search(self, namespace: str, query: str, k: int = 5):
        """Search specific namespace"""
        vs = self.get_namespace(namespace)
        return vs.similarity_search(query, k=k)
    
    def search_all(self, query: str, k: int = 5):
        """Search across all namespaces"""
        all_results = []
        
        for namespace, vs in self.namespaces.items():
            results = vs.similarity_search(query, k=k)
            for doc in results:
                doc.metadata["namespace"] = namespace
            all_results.extend(results)
        
        # Sort by relevance if needed
        return all_results[:k]

# Usage
ns_store = NamespacedVectorStore(embeddings)
ns_store.add_documents("docs", documentation)
ns_store.add_documents("code", code_examples)

# Search specific type
docs = ns_store.search("docs", "how to install")

# Search everything
all_results = ns_store.search_all("python tutorial")
```

---

## 📝 Practice Questions

### Conceptual
1. Compare Pinecone vs self-hosted vector databases.
2. When would you use hybrid search over pure vector search?
3. Explain HNSW vs IVF indexing algorithms.
4. What are the trade-offs of different distance metrics?
5. How do you handle vector database scaling?

### Coding Challenges  
1. Implement a production vector store with caching and monitoring.
2. Build a hybrid retriever combining vector and BM25 search.
3. Create a multi-namespace vector store for different data types.
4. Implement connection pooling for vector database clients.
5. Build a benchmarking system to compare vector database performance.

---

## 🎯 Key Takeaways

- ✅ Choose vector DB based on deployment model, scale, and features
- ✅ Pinecone = managed, Weaviate = hybrid, Chroma = embedded, FAISS = performance
- ✅ Hybrid search combines semantic and keyword matching
- ✅ Reranking improves result quality
- ✅ Production needs caching, pooling, monitoring
- ✅ Namespace/partition large datasets
- ✅ Distance metrics affect search quality

 ---

**[Continue to Chapter 14: Building Production RAG Systems →](./14_Production_RAG_Systems.md)**

---

*[← Previous Chapter](./12_Memory_and_State_Management.md) | [Back to README](./README.md) | [Next Chapter →](./14_Production_RAG_Systems.md)*
