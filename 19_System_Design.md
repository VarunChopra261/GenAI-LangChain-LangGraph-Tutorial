# Chapter 19: System Design for GenAI

*Design principles, patterns, and architectures for production GenAI systems*

---

## Design Principles

### 1. Modularity
```python
# Good: Modular design
class EmbeddingService:
    """Separate service for embeddings"""
    pass

class VectorStoreService:
    """Separate service for vector storage"""
    pass

class LLMService:
    """Separate service for LLM calls"""
    pass

class RAGOrchestrator:
    """Orchestrates the components"""
    def __init__(self, embedding: EmbeddingService, vectorstore: VectorStoreService, llm: LLMService):
        self.embedding = embedding
        self.vectorstore = vectorstore
        self.llm = llm
```

### 2. Scalability
```python
# Horizontal scaling with load balancing
"""
                Load Balancer
                      ↓
        ┌─────────────┼─────────────┐
        ↓             ↓             ↓
    Instance 1    Instance 2    Instance 3
        ↓             ↓             ↓
    Shared Vector DB + Cache (Redis)
"""
```

### 3. Reliability
```python
from tenacity import retry, stop_after_attempt, wait_exponential

class ReliableRAG:
    """RAG with retries and fallbacks"""
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    def query_with_retry(self, question: str):
        """Retry on failure"""
        return self.rag_chain.invoke(question)
    
    def query_with_fallback(self, question: str):
        """Fallback to simpler model"""
        try:
            return self.gpt4_chain.invoke(question)
        except Exception:
            return self.gpt35_chain.invoke(question)
```

---

## Reference Architectures

### Architecture 1: Simple Chatbot
```
┌─────────────┐
│   User UI   │
└──────┬──────┘
       ↓
┌──────────────────┐
│  FastAPI Backend │
│    - Auth        │
│    - Rate Limit  │
└──────┬───────────┘
       ↓
┌──────────────────┐
│   LLM (GPT-4)    │
│   + Memory       │
└──────────────────┘
```

**Implementation:**
```python
from fastapi import FastAPI, HTTPException
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

app = FastAPI()

# In-memory sessions (use Redis in production)
sessions = {}

@app.post("/chat/{session_id}")
async def chat(session_id: str, message: str):
    # Get or create session
    if session_id not in sessions:
        memory = ConversationBufferMemory()
        llm = ChatOpenAI(model="gpt-4")
        sessions[session_id] = ConversationChain(llm=llm, memory=memory)
    
    chain = sessions[session_id]
    response = chain.predict(input=message)
    
    return {"response": response}
```

### Architecture 2: Enterprise RAG System
```
                    ┌──────────────┐
                    │  API Gateway │
                    │   (Kong)     │
                    └───────┬──────┘
                            ↓
                ┌───────────┴───────────┐
                ↓                       ↓
        ┌───────────────┐       ┌──────────────┐
        │ Query Service │       │ Index Service│
        │  - Retrieval  │       │  - Document  │
        │  - Generation │       │    Upload    │
        └───────┬───────┘       └──────┬───────┘
                ↓                       ↓
        ┌───────────────────────────────────┐
        │     Shared Services Layer         │
        │  ┌─────────┐  ┌────────────────┐ │
        │  │  Redis  │  │ Vector DB      │ │
        │  │  Cache  │  │ (Pinecone)     │ │
        │  └─────────┘  └────────────────┘ │
        └───────────────────────────────────┘
                        ↓
                ┌──────────────┐
                │  Monitoring  │
                │ (Prometheus) │
                └──────────────┘
```

**Query Service:**
```python
from fastapi import FastAPI
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
from langchain.vectorstores import Pinecone
from redis import Redis
import json

app = FastAPI()
redis_client = Redis(host='redis', port=6379)

class QueryService:
    def __init__(self):
        self.vectorstore = Pinecone(index_name="docs")
        self.llm = ChatOpenAI(model="gpt-4")
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=self.vectorstore.as_retriever()
        )
    
    async def query(self, question: str):
        # Check cache
        cache_key = f"query:{hash(question)}"
        cached = redis_client.get(cache_key)
        
        if cached:
            return json.loads(cached)
        
        # Generate answer
        result = self.qa_chain.invoke({"query": question})
        
        # Cache for 1 hour
        redis_client.setex(cache_key, 3600, json.dumps(result))
        
        return result

query_service = QueryService()

@app.post("/query")
async def query(question: str):
    return await query_service.query(question)
```

**Index Service:**
```python
from fastapi import FastAPI, UploadFile
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Pinecone

app = FastAPI()

class IndexService:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
    
    async def index_document(self, file_path: str):
        # Load
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        # Split
        texts = self.text_splitter.split_documents(documents)
        
        # Index
        Pinecone.from_documents(
            texts,
            self.embeddings,
            index_name="docs"
        )

index_service = IndexService()

@app.post("/index")
async def index_document(file: UploadFile):
    # Save temporarily
    file_path = f"/tmp/{file.filename}"
    with open(file_path, "wb") as f:
        f.write(await file.read())
    
    # Index
    await index_service.index_document(file_path)
    
    return {"status": "indexed"}
```

### Architecture 3: Multi-Tenant SaaS
```
                        User 1    User 2    User 3
                           ↓        ↓        ↓
                        ┌──────────────────────┐
                        │   API Gateway        │
                        │   + Authentication   │
                        └──────────┬───────────┘
                                   ↓
                        ┌──────────────────────┐
                        │   Tenant Router      │
                        └──────────┬───────────┘
                                   ↓
                ┌──────────────────┴──────────────────┐
                ↓                                     ↓
        ┌──────────────┐                    ┌──────────────┐
        │  Tenant 1    │                    │  Tenant 2    │
        │  Namespace   │                    │  Namespace   │
        └──────────────┘                    └──────────────┘
```

**Implementation:**
```python
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

app = FastAPI()
security = HTTPBearer()

class MultiTenantRAG:
    """Isolated RAG per tenant"""
    
    def get_tenant_id(self, credentials: HTTPAuthorizationCredentials) -> str:
        """Extract tenant ID from JWT"""
        # Decode JWT and extract tenant_id
        token = credentials.credentials
        # ... JWT validation ...
        return "tenant_123"
    
    def get_tenant_vectorstore(self, tenant_id: str):
        """Get tenant-specific vectorstore"""
        return Pinecone(
            index_name="main",
            namespace=tenant_id  # Isolated namespace
        )
    
    def query(self, question: str, tenant_id: str):
        """Query for specific tenant"""
        vectorstore = self.get_tenant_vectorstore(tenant_id)
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=ChatOpenAI(model="gpt-4"),
            retriever=vectorstore.as_retriever()
        )
        
        return qa_chain.invoke({"query": question})

rag = MultiTenantRAG()

@app.post("/query")
async def query(
    question: str,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    tenant_id = rag.get_tenant_id(credentials)
    return rag.query(question, tenant_id)
```

---

## Design Patterns

### Pattern 1: Command Pattern for Agents
```python
from abc import ABC, abstractmethod

class Command(ABC):
    """Abstract command"""
    
    @abstractmethod
    def execute(self):
        pass

class SearchCommand(Command):
    """Web search command"""
    
    def __init__(self, query: str):
        self.query = query
    
    def execute(self):
        # Execute web search
        return search(self.query)

class CalculateCommand(Command):
    """Calculator command"""
    
    def __init__(self, expression: str):
        self.expression = expression
    
    def execute(self):
        return eval(self.expression)

class Agent:
    """Agent that executes commands"""
    
    def __init__(self):
        self.commands = {
            "search": SearchCommand,
            "calculate": CalculateCommand
        }
    
    def run(self, command_name: str, *args):
        command_class = self.commands[command_name]
        command = command_class(*args)
        return command.execute()
```

### Pattern 2: Observer Pattern for Monitoring
```python
from typing import List

class Observer(ABC):
    """Abstract observer"""
    
    @abstractmethod
    def update(self, event: dict):
        pass

class LoggingObserver(Observer):
    """Log all events"""
    
    def update(self, event: dict):
        print(f"LOG: {event}")

class MetricsObserver(Observer):
    """Track metrics"""
    
    def __init__(self):
        self.metrics = {}
    
    def update(self, event: dict):
        if event["type"] == "query":
            self.metrics["total_queries"] = self.metrics.get("total_queries", 0) + 1

class ObservableRAG:
    """RAG with observers"""
    
    def __init__(self):
        self.observers: List[Observer] = []
    
    def attach(self, observer: Observer):
        self.observers.append(observer)
    
    def notify(self, event: dict):
        for observer in self.observers:
            observer.update(event)
    
    def query(self, question: str):
        self.notify({"type": "query", "question": question})
        
        # Execute query
        result = self.rag_chain.invoke(question)
        
        self.notify({"type": "response", "result": result})
        
        return result

# Usage
rag = ObservableRAG()
rag.attach(LoggingObserver())
rag.attach(MetricsObserver())

rag.query("What is AI?")
```

### Pattern 3: Strategy Pattern for Model Selection
```python
class LLMStrategy(ABC):
    """Abstract LLM strategy"""
    
    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass

class GPT4Strategy(LLMStrategy):
    """Use GPT-4"""
    
    def generate(self, prompt: str) -> str:
        return ChatOpenAI(model="gpt-4").invoke(prompt).content

class GPT35Strategy(LLMStrategy):
    """Use GPT-3.5"""
    
    def generate(self, prompt: str) -> str:
        return ChatOpenAI(model="gpt-3.5-turbo").invoke(prompt).content

class AdaptiveRAG:
    """RAG that selects model based on query complexity"""
    
    def __init__(self):
        self.strategies = {
            "simple": GPT35Strategy(),
            "complex": GPT4Strategy()
        }
    
    def classify_complexity(self, question: str) -> str:
        """Classify query as simple or complex"""
        if len(question.split()) < 10:
            return "simple"
        return "complex"
    
    def query(self, question: str):
        complexity = self.classify_complexity(question)
        strategy = self.strategies[complexity]
        
        return strategy.generate(question)
```

---

## Decision Frameworks

### When to Use LangGraph vs Simple Chains

**Use Simple Chains when:**
- Linear workflow (input → process → output)
- No conditional logic needed
- No cycles or loops required
- Single-pass processing

**Use LangGraph when:**
- Conditional routing needed
- Cycles/loops required (iterative refinement)
- Human-in-the-loop
- Complex multi-step workflows
- State persistence needed

### Vector DB Selection

| Requirement | Recommended DB | Reason |
|-------------|---------------|--------|
| Quick prototype | Chroma | Embedded, no setup |
| Production scale | Pinecone | Managed, auto-scaling |
| On-premise | Weaviate | Self-hosted, full control |
| Highest performance | FAISS | In-memory, fastest |
| Hybrid search | Weaviate | Built-in hybrid |

### Model Selection

```python
def select_model(use_case: str) -> str:
    """Model selection decision tree"""
    
    decision_tree = {
        "simple_qa": "gpt-3.5-turbo",  # Fast, cheap
        "complex_reasoning": "gpt-4",   # Best quality
        "code_generation": "gpt-4",     # Best at code
        "embeddings": "text-embedding-ada-002",  # Standard
        "chat": "gpt-3.5-turbo",        # Good balance
        "analysis": "gpt-4"             # Deep understanding
    }
    
    return decision_tree.get(use_case, "gpt-3.5-turbo")
```

---

## 📝 Key Takeaways

**Design Principles:**
- ✅ Modularity: Separate concerns into services
- ✅ Scalability: Design for horizontal scaling
- ✅ Reliability: Implement retries and fallbacks
- ✅ Observability: Monitor everything
- ✅ Security: Authenticate, rate limit, validate

**Architectures:**
- ✅ Simple chatbot for basic use cases
- ✅ Enterprise RAG for production
- ✅ Multi-tenant for SaaS
- ✅ Microservices for scale

**Patterns:**
- ✅ Command pattern for agent actions
- ✅ Observer pattern for monitoring
- ✅ Strategy pattern for model selection
- ✅ Repository pattern for data access

---

**[Continue to Chapter 20: Interview Questions →](./20_Interview_Questions.md)**

*[← Previous Chapter](./18_Projects.md) | [Back to README](./README.md) | [Next Chapter →](./20_Interview_Questions.md)*
