# Chapter 6: Retrieval Augmented Generation (RAG)

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- What RAG is and why it's essential
- RAG architecture and components
- Document loading and preprocessing strategies
- Text chunking techniques and best practices
- Embedding strategies for optimal retrieval
- Vector store selection and optimization
- Retrieval strategies (similarity, MMR, hybrid)
- Query transformation techniques
- Context compression and filtering
- Advanced RAG patterns
- RAG evaluation metrics
- Production RAG system design

---

## 1. What is RAG and Why It Matters

### The Problem RAG Solves

**Without RAG:**
```
User: "What's our company's Q4 revenue?"
LLM: "I don't have access to your company's financial data."
     ❌ Can't answer without training on that data
     ❌ Would need expensive fine-tuning
     ❌ Data becomes stale immediately
```

**With RAG:**
```
User: "What's our company's Q4 revenue?"
System:
1. Retrieves relevant financial documents
2. Provides them as context to LLM
3. LLM answers based on retrieved context
LLM: "According to the Q4 report, revenue was $2.5M"
     ✅ Accurate, current information
     ✅ No fine-tuning needed
     ✅ Easy to update knowledge
```

### RAG Architecture

```
┌────────────────────────────────────────────────────┐
│              RAG SYSTEM ARCHITECTURE                │
└────────────────────────────────────────────────────┘

INDEXING PHASE (Done Once):
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Documents   │ →   │   Split      │ →   │   Embed      │
│              │     │   into       │     │   chunks     │
│ • PDFs       │     │   chunks     │     │              │
│ • Web pages  │     │              │     │              │
│ • Databases  │     │              │     │              │
└──────────────┘     └──────────────┘     └──────────────┘
                                                  ↓
                                          ┌──────────────┐
                                          │ Vector Store │
                                          │   (Indexed)  │
                                          └──────────────┘

QUERY PHASE (Every Request):
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│ User Query   │ →   │   Embed      │ →   │   Search     │
│              │     │   query      │     │ vector store │
└──────────────┘     └──────────────┘     └──────────────┘
                                                  ↓
                                          ┌──────────────┐
                                          │   Retrieve   │
                                          │  relevant    │
                                          │   chunks     │
                                          └──────────────┘
                                                  ↓
                         ┌────────────────────────────────────┐
                         │  Combine: Query + Retrieved Chunks │
                         └────────────────────────────────────┘
                                                  ↓
                                          ┌──────────────┐
                                          │     LLM      │
                                          │  generates   │
                                          │   answer     │
                                          └──────────────┘
```

### When to Use RAG

✅ **Use RAG When:**
- Need to query private/proprietary data
- Data changes frequently (news, prices, inventory)
- Need source citations and transparency
- Want to update knowledge without retraining
- Cost-effective solution needed
- Domain-specific knowledge required

❌ **Don't Use RAG When:**
- Task is purely creative (no factual basis needed)
- Simple, general knowledge queries
- Latency must be minimal (retrieval adds overhead)
- Data fits in context window easily

---

## 2. Complete RAG Implementation

### Basic RAG System

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough

class BasicRAG:
    """Basic RAG implementation"""
    
    def __init__(self, documents_path: str):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)
        self.embeddings = OpenAIEmbeddings()
        self._setup_vectorstore(documents_path)
        self._setup_chain()
    
    def _setup_vectorstore(self, documents_path: str):
        """Load documents and create vector store"""
        # Load all text files
        loader = DirectoryLoader(
            documents_path,
            glob="**/*.txt",
            loader_cls=TextLoader
        )
        documents = loader.load()
        print(f"Loaded {len(documents)} documents")
        
        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks")
        
        # Create vector store
        self.vectorstore = Chroma.from_documents(
            chunks,
            self.embeddings,
            collection_name="basic_rag"
        )
        
        # Create retriever
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": 3}
        )
    
    def _setup_chain(self):
        """Create RAG chain"""
        template = """Answer the question based only on the following context:

Context:
{context}

Question: {question}

Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        # Create chain
        self.chain = (
            {
                "context": self.retriever,
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
    
    def query(self, question: str) -> str:
        """Query the RAG system"""
        return self.chain.invoke(question)

# Usage
rag = BasicRAG("./documents")
answer = rag.query("What is the company vacation policy?")
print(answer)
```

---

## 3. Document Loading Strategies

### 3.1 Multiple File Types

```python
from langchain.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    UnstructuredMarkdownLoader,
    UnstructuredHTMLLoader
)

class MultiFormatLoader:
    """Load documents from multiple formats"""
    
    def __init__(self):
        self.loaders = {
            '.txt': TextLoader,
            '.pdf': PyPDFLoader,
            '.csv': CSVLoader,
            '.md': UnstructuredMarkdownLoader,
            '.html': UnstructuredHTMLLoader
        }
    
    def load_document(self, file_path: str):
        """Load document based on extension"""
        import os
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext not in self.loaders:
            raise ValueError(f"Unsupported file type: {ext}")
        
        loader_class = self.loaders[ext]
        loader = loader_class(file_path)
        return loader.load()
    
    def load_directory(self, dir_path: str):
        """Load all supported documents from directory"""
        import os
        documents = []
        
        for root, dirs, files in os.walk(dir_path):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    docs = self.load_document(file_path)
                    documents.extend(docs)
                    print(f"✓ Loaded {file}")
                except Exception as e:
                    print(f"✗ Failed to load {file}: {e}")
        
        return documents

# Usage
loader = MultiFormatLoader()
documents = loader.load_directory("./knowledge_base")
```

### 3.2 Web Scraping

```python
from langchain.document_loaders import WebBaseLoader
import requests
from bs4 import BeautifulSoup

class WebDocumentLoader:
    """Load and process web pages"""
    
    def load_url(self, url: str):
        """Load single URL"""
        loader = WebBaseLoader(url)
        return loader.load()
    
    def load_sitemap(self, sitemap_url: str):
        """Load all URLs from sitemap"""
        response = requests.get(sitemap_url)
        soup = BeautifulSoup(response.content, 'xml')
        
        urls = [loc.text for loc in soup.find_all('loc')]
        print(f"Found {len(urls)} URLs in sitemap")
        
        documents = []
        for url in urls:
            try:
                docs = self.load_url(url)
                documents.extend(docs)
                print(f"✓ Loaded {url}")
            except Exception as e:
                print(f"✗ Failed {url}: {e}")
        
        return documents

# Usage
web_loader = WebDocumentLoader()
docs = web_loader.load_sitemap("https://example.com/sitemap.xml")
```

### 3.3 Database Loading

```python
from langchain.document_loaders import SQLDatabaseLoader
from langchain.schema import Document

class DatabaseDocumentLoader:
    """Load documents from database"""
    
    def __init__(self, connection_string: str):
        self.connection_string = connection_string
    
    def load_table(self, table_name: str, content_column: str):
        """Load data from database table"""
        query = f"SELECT * FROM {table_name}"
        
        loader = SQLDatabaseLoader(
            query=query,
            db=self.connection_string
        )
        
        return loader.load()
    
    def load_with_metadata(self, query: str, content_col: str, metadata_cols: list):
        """Load with custom metadata"""
        import sqlite3
        
        conn = sqlite3.connect(self.connection_string)
        cursor = conn.execute(query)
        
        documents = []
        for row in cursor.fetchall():
            content = row[content_col]
            metadata = {col: row[col] for col in metadata_cols}
            
            doc = Document(
                page_content=content,
                metadata=metadata
            )
            documents.append(doc)
        
        conn.close()
        return documents

# Usage
db_loader = DatabaseDocumentLoader("sqlite:///data.db")
docs = db_loader.load_table("articles", "content")
```

---

## 4. Text Chunking Strategies

### 4.1 Why Chunking Matters

```
Problem: Large document (50,000 tokens)
         • Exceeds context window
         • Irrelevant info included
         • Expensive to process

Solution: Split into chunks (500-1000 tokens each)
         • Fits in context
         • Only relevant chunks retrieved
         • Cost-effective
```

### 4.2 Chunking Strategies Compared

```python
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
    MarkdownTextSplitter
)

# Sample text
text = """# Python Programming

Python is a high-level programming language.

## Features
- Easy to learn
- Versatile
- Large community

## Applications
Python is used for web development, data science, and more."""

# 1. Character Splitter (splits on single separator)
char_splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=100,
    chunk_overlap=20
)
char_chunks = char_splitter.split_text(text)
print(f"Character splitter: {len(char_chunks)} chunks")

# 2. Recursive Splitter (tries multiple separators)
recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    separators=["\n\n", "\n", " ", ""]
)
recursive_chunks = recursive_splitter.split_text(text)
print(f"Recursive splitter: {len(recursive_chunks)} chunks")

# 3. Token Splitter (splits by token count)
token_splitter = TokenTextSplitter(
    chunk_size=50,
    chunk_overlap=10
)
token_chunks = token_splitter.split_text(text)
print(f"Token splitter: {len(token_chunks)} chunks")

# 4. Markdown Splitter (preserves structure)
md_splitter = MarkdownTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)
md_chunks = md_splitter.split_text(text)
print(f"Markdown splitter: {len(md_chunks)} chunks")
```

### 4.3 Optimal Chunk Size

```python
def find_optimal_chunk_size(documents, embedding_model, test_queries):
    """Benchmark different chunk sizes"""
    import time
    
    chunk_sizes = [200, 500, 1000, 2000]
    results = {}
    
    for size in chunk_sizes:
        print(f"\nTesting chunk size: {size}")
        
        # Create splitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=size // 5  # 20% overlap
        )
        chunks = splitter.split_documents(documents)
        
        # Create vector store
        vectorstore = Chroma.from_documents(
            chunks,
            embedding_model
        )
        
        # Test retrieval
        start_time = time.time()
        for query in test_queries:
            results_list = vectorstore.similarity_search(query, k=3)
        retrieval_time = time.time() - start_time
        
        results[size] = {
            'num_chunks': len(chunks),
            'avg_chunk_size': sum(len(c.page_content) for c in chunks) / len(chunks),
            'retrieval_time': retrieval_time,
            'time_per_query': retrieval_time / len(test_queries)
        }
    
    # Print results
    for size, metrics in results.items():
        print(f"\n{size} chars:")
        print(f"  Chunks: {metrics['num_chunks']}")
        print(f"  Avg size: {metrics['avg_chunk_size']:.0f}")
        print(f"  Time/query: {metrics['time_per_query']:.3f}s")
    
    return results

# Usage
# results = find_optimal_chunk_size(
#     documents=docs,
#     embedding_model=OpenAIEmbeddings(),
#     test_queries=["What is Python?", "How to use loops?"]
# )
```

### 4.4 Semantic Chunking

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import numpy as np

class SemanticChunker:
    """Split text based on semantic similarity"""
    
    def __init__(self, embeddings, similarity_threshold=0.5):
        self.embeddings = embeddings
        self.threshold = similarity_threshold
    
    def split_text(self, text: str, initial_chunk_size=500):
        """Split text semantically"""
        # First, do initial split
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=initial_chunk_size,
            chunk_overlap=0
        )
        initial_chunks = splitter.split_text(text)
        
        # Embed all chunks
        embeddings = self.embeddings.embed_documents(initial_chunks)
        
        # Merge similar adjacent chunks
        final_chunks = [initial_chunks[0]]
        current_embedding = embeddings[0]
        
        for i in range(1, len(initial_chunks)):
            similarity = self._cosine_similarity(
                current_embedding,
                embeddings[i]
            )
            
            if similarity > self.threshold:
                # Merge with previous chunk
                final_chunks[-1] += " " + initial_chunks[i]
                # Update embedding
                current_embedding = self.embeddings.embed_query(final_chunks[-1])
            else:
                # Start new chunk
                final_chunks.append(initial_chunks[i])
                current_embedding = embeddings[i]
        
        return final_chunks
    
    def _cosine_similarity(self, vec1, vec2):
        """Calculate cosine similarity"""
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# Usage
semantic_chunker = SemanticChunker(
    embeddings=OpenAIEmbeddings(),
    similarity_threshold=0.7
)
chunks = semantic_chunker.split_text(long_text)
```

---

## 5. Retrieval Strategies

### 5.1 Similarity Search (Basic)

```python
# Most basic retrieval
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

docs = retriever.invoke("What is machine learning?")
```

### 5.2 MMR (Maximum Marginal Relevance)

Returns diverse results, not just similar ones.

```python
# MMR retrieval - balances relevance and diversity
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,           # Number of docs to return
        "fetch_k": 20,    # Number of docs to fetch initially
        "lambda_mult": 0.5  # 0=diverse, 1=similar
    }
)

docs = retriever.invoke("Tell me about Python")
```

**How MMR Works:**
```
1. Fetch top 20 similar documents (fetch_k=20)
2. Select most relevant document
3. For remaining selections:
   - Find documents relevant to query
   - But dissimilar to already selected documents
4. Return 5 diverse documents (k=5)
```

### 5.3 Similarity Score Threshold

Only return documents above confidence threshold.

```python
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "score_threshold": 0.7,  # Only return if similarity > 0.7
        "k": 10
    }
)

docs = retriever.invoke("quantum computing")
print(f"Found {len(docs)} documents above threshold")
```

### 5.4 Multi-Query Retrieval

Generate multiple query variations for better recall.

```python
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4", temperature=0)

# Multi-query retriever
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(),
    llm=llm
)

# Single query generates multiple variations
question = "What are the health benefits of exercise?"

# Internally generates queries like:
# - "What are the health benefits of exercise?"
# - "How does physical activity improve health?"
# - "What are the advantages of working out?"
# - "Why is exercise good for you?"

docs = multi_query_retriever.invoke(question)
```

### 5.5 Contextual Compression

Compress retrieved documents to only relevant parts.

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

llm = ChatOpenAI(model="gpt-4", temperature=0)

# Create compressor
compressor = LLMChainExtractor.from_llm(llm)

# Wrap base retriever with compression
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)

# Retrieved docs are compressed to only relevant sentences
question = "What is the company vacation policy?"
compressed_docs = compression_retriever.invoke(question)

for doc in compressed_docs:
    print(f"Compressed: {doc.page_content}")
    print(f"Original length: {len(doc.metadata.get('original_content', ''))}")
    print()
```

---

## 6. Advanced RAG Patterns

### 6.1 Self-Query Retriever

Automatically extract filters from queries.

```python
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo

# Define metadata schema
metadata_field_info = [
    AttributeInfo(
        name="author",
        description="The author of the document",
        type="string"
    ),
    AttributeInfo(
        name="date",
        description="The date the document was published",
        type="string"
    ),
    AttributeInfo(
        name="category",
        description="The category of the document",
        type="string"
    )
]

document_content_description = "Technical documentation and tutorials"

# Create self-query retriever
self_query_retriever = SelfQueryRetriever.from_llm(
    llm=ChatOpenAI(model="gpt-4"),
    vectorstore=vectorstore,
    document_contents=document_content_description,
    metadata_field_info=metadata_field_info
)

# Query automatically extracts filters
query = "Show me Python tutorials written by John after 2023"
# Internally converts to:
# - Search query: "Python tutorials"
# - Filter: author="John" AND date>"2023"

docs = self_query_retriever.invoke(query)
```

### 6.2 Parent Document Retriever

Retrieve small chunks but return larger parent documents for context.

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore

# Create parent document retriever
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)

store = InMemoryStore()

parent_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter
)

# Add documents
parent_retriever.add_documents(documents)

# Searches small chunks (400 chars) but returns large parent chunks (2000 chars)
docs = parent_retriever.invoke("machine learning algorithms")
```

### 6.3 Ensemble Retriever

Combine multiple retrieval methods.

```python
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers import BM25Retriever

# Dense retrieval (vector-based)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# Sparse retrieval (keyword-based)
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 5

# Combine both with weights
ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.7, 0.3]  # 70% vector, 30% BM25
)

# Best of both worlds: semantic + keyword matching
docs = ensemble_retriever.invoke("Python programming tutorial")
```

---

## 7. Production RAG System

```python
from typing import Optional, List, Dict
import logging

class ProductionRAG:
    """Production-ready RAG system with monitoring and error handling"""
    
    def __init__(
        self,
        documents_path: str,
        embedding_model: str = "text-embedding-ada-002",
        llm_model: str = "gpt-4",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        self.logger = logging.getLogger(__name__)
        self._setup_models(embedding_model, llm_model)
        self._setup_vectorstore(documents_path, chunk_size, chunk_overlap)
        self._setup_chain()
        self.query_count = 0
        self.cache = {}
    
    def _setup_models(self, embedding_model: str, llm_model: str):
        """Initialize models"""
        try:
            self.embeddings = OpenAIEmbeddings(model=embedding_model)
            self.llm = ChatOpenAI(model=llm_model, temperature=0)
            self.logger.info("Models initialized successfully")
        except Exception as e:
            self.logger.error(f"Model initialization failed: {e}")
            raise
    
    def _setup_vectorstore(self, path: str, chunk_size: int, overlap: int):
        """Setup vector store with documents"""
        try:
            # Load documents
            loader = DirectoryLoader(path, glob="**/*.txt")
            documents = loader.load()
            self.logger.info(f"Loaded {len(documents)} documents")
            
            # Split
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=overlap
            )
            chunks = splitter.split_documents(documents)
            self.logger.info(f"Created {len(chunks)} chunks")
            
            # Create vector store
            self.vectorstore = Chroma.from_documents(
                chunks,
                self.embeddings,
                collection_name="production_rag"
            )
            
            # Setup retrievers
            self.similarity_retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": 3}
            )
            
            self.mmr_retriever = self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 3, "fetch_k": 10}
            )
            
            self.logger.info("Vector store setup complete")
            
        except Exception as e:
            self.logger.error(f"Vector store setup failed: {e}")
            raise
    
    def _setup_chain(self):
        """Create RAG chain"""
        template = """You are a helpful AI assistant. Answer the question based on the context provided.

Context:
{context}

Question: {question}

Instructions:
- Answer based only on the context
- If the context doesn't contain the answer, say "I don't have enough information"
- Cite sources when possible
- Be concise but complete

Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        self.chain = (
            {
                "context": self.similarity_retriever,
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
    
    def query(
        self,
        question: str,
        use_cache: bool = True,
        retrieval_method: str = "similarity"
    ) -> Dict:
        """
        Query the RAG system
        
        Args:
            question: User question
            use_cache: Whether to use cached results
            retrieval_method: 'similarity' or 'mmr'
        
        Returns:
            Dict with answer, sources, and metadata
        """
        import time
        import hashlib
        
        self.query_count += 1
        start_time = time.time()
        
        try:
            # Check cache
            if use_cache:
                cache_key = hashlib.md5(question.encode()).hexdigest()
                if cache_key in self.cache:
                    self.logger.info(f"Cache hit for query {self.query_count}")
                    return self.cache[cache_key]
            
            # Retrieve documents
            retriever = (
                self.mmr_retriever if retrieval_method == "mmr"
                else self.similarity_retriever
            )
            
            retrieved_docs = retriever.invoke(question)
            
            # Generate answer
            answer = self.chain.invoke(question)
            
            # Prepare result
            result = {
                "answer": answer,
                "sources": [
                    {
                        "content": doc.page_content[:200] + "...",
                        "metadata": doc.metadata
                    }
                    for doc in retrieved_docs
                ],
                "query_id": self.query_count,
                "retrieval_method": retrieval_method,
                "execution_time": time.time() - start_time
            }
            
            # Cache result
            if use_cache:
                self.cache[cache_key] = result
            
            self.logger.info(
                f"Query {self.query_count} completed in {result['execution_time']:.2f}s"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            return {
                "answer": "An error occurred processing your question.",
                "error": str(e),
                "query_id": self.query_count
            }
    
    def get_stats(self) -> Dict:
        """Get system statistics"""
        return {
            "total_queries": self.query_count,
            "cache_size": len(self.cache),
            "vector_store_size": self.vectorstore._collection.count()
        }

# Usage
rag_system = ProductionRAG(
    documents_path="./knowledge_base",
    chunk_size=1000,
    chunk_overlap=200
)

result = rag_system.query("What is our refund policy?")
print(f"Answer: {result['answer']}")
print(f"\nSources:")
for i, source in enumerate(result['sources'], 1):
    print(f"{i}. {source['metadata']}")

print(f"\nExecution time: {result['execution_time']:.2f}s")
print(f"\nSystem stats: {rag_system.get_stats()}")
```

---

## 8. RAG Evaluation

### 8.1 Evaluation Metrics

```python
from langchain.evaluation import load_evaluator

class RAGEvaluator:
    """Evaluate RAG system performance"""
    
    def __init__(self):
        self.faithfulness_evaluator = load_evaluator("faithfulness")
        self.relevance_evaluator = load_evaluator("relevance")
    
    def evaluate_answer(
        self,
        question: str,
        answer: str,
        retrieved_context: List[str],
        ground_truth: Optional[str] = None
    ) -> Dict:
        """Comprehensive evaluation"""
        
        results = {}
        
        # 1. Faithfulness (does answer match context?)
        context_str = "\n\n".join(retrieved_context)
        faithfulness = self.faithfulness_evaluator.evaluate_strings(
            prediction=answer,
            input=question,
            reference=context_str
        )
        results["faithfulness"] = faithfulness["score"]
        
        # 2. Relevance (is answer relevant to question?)
        relevance = self.relevance_evaluator.evaluate_strings(
            prediction=answer,
            input=question
        )
        results["relevance"] = relevance["score"]
        
        # 3. Accuracy (if ground truth available)
        if ground_truth:
            accuracy = self._calculate_accuracy(answer, ground_truth)
            results["accuracy"] = accuracy
        
        return results
    
    def _calculate_accuracy(self, answer: str, ground_truth: str) -> float:
        """Simple accuracy calculation"""
        # In production, use more sophisticated metrics
        answer_words = set(answer.lower().split())
        truth_words = set(ground_truth.lower().split())
        
        intersection = answer_words.intersection(truth_words)
        union = answer_words.union(truth_words)
        
        return len(intersection) / len(union) if union else 0.0

# Usage
evaluator = RAGEvaluator()

question = "What is Python?"
answer = "Python is a programming language."
context = ["Python is a high-level programming language created by Guido van Rossum."]

scores = evaluator.evaluate_answer(question, answer, context)
print(f"Faithfulness: {scores['faithfulness']}")
print(f"Relevance: {scores['relevance']}")
```

---

## 📝 Practice Questions

### Conceptual Questions
1. Explain the difference between RAG and fine-tuning. When would you use each?
2. Why is chunk overlap important in text splitting?
3. What is MMR and how does it differ from similarity search?
4. Explain the parent document retriever pattern.
5. What are the trade-offs between small and large chunk sizes?

### Coding Questions
1. Implement a RAG system that can handle PDFs, CSVs, and web pages.
2. Create a semantic chunker that splits text based on topic changes.
3. Build a retrieval system that combines multiple retrieval methods.
4. Implement a caching layer for RAG queries.
5. Create an evaluation framework for your RAG system.

---

## 🎯 Key Takeaways

- ✅ RAG enables LLMs to access external knowledge without fine-tuning
- ✅ Chunk size affects retrieval quality: 500-1000 chars is often optimal
- ✅ Use overlap (100-200 chars) to maintain context across chunks
- ✅ MMR retrieval provides diverse results, similarity gives relevant ones
- ✅ Production RAG needs caching, error handling, and monitoring
- ✅ Evaluate RAG systems on faithfulness, relevance, and accuracy
- ✅ Contextual compression reduces token usage while maintaining quality

---

**[Continue to Chapter 7: Tools and Function Calling →](./07_Tools_and_Function_Calling.md)**

---

*[← Previous Chapter](./05_Prompts_and_Chains.md) | [Back to README](./README.md) | [Next Chapter →](./07_Tools_and_Function_Calling.md)*
