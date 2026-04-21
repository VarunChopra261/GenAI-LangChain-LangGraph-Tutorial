# Chapter 15-17: Production, Evaluation & Debugging

*This consolidated chapter covers Production Systems, Evaluation/Observability, and Debugging/Optimization*

---

# Part 15: Production GenAI Systems

## System Architecture

### Microservices Architecture
```
User Request
    ↓
API Gateway (Rate Limiting, Auth)
    ↓
Load Balancer
    ↓
    ├→ LLM Service (GPT-4)
    ├→ Embedding Service (text-embedding-ada-002)
    ├→ Vector DB Service (Pinecone)
    ├→ Cache Layer (Redis)
    └→ Monitoring Service (Prometheus)
```

### Complete Production Stack
```python
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from redis import Redis
import prometheus_client
from circuitbreaker import circuit

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"]
)

# Redis cache
redis_client = Redis(host='localhost', port=6379, decode_responses=True)

# Circuit breaker for LLM calls
@circuit(failure_threshold=5, recovery_timeout=60)
async def call_llm(prompt: str):
    """LLM call with circuit breaker"""
    return await llm.ainvoke(prompt)

# Rate limiting
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/query")
@limiter.limit("10/minute")
async def query(request: Request):
    """Rate-limited endpoint"""
    pass
```

### Caching Strategy
```python
import hashlib
import json

class MultiLevelCache:
    """L1: Memory, L2: Redis, L3: Database"""
    
    def __init__(self):
        self.memory_cache = {}  # L1
        self.redis = Redis()    # L2
    
    def get(self, key: str):
        # L1: Memory
        if key in self.memory_cache:
            return self.memory_cache[key]
        
        # L2: Redis
        redis_value = self.redis.get(key)
        if redis_value:
            self.memory_cache[key] = json.loads(redis_value)
            return self.memory_cache[key]
        
        return None
    
    def set(self, key: str, value, ttl: int = 3600):
        # Set in both layers
        self.memory_cache[key] = value
        self.redis.setex(key, ttl, json.dumps(value))
```

### Monitoring
```python
from prometheus_client import Counter, Histogram, generate_latest
import time

# Metrics
request_count = Counter('genai_requests_total', 'Total requests')
request_duration = Histogram('genai_request_duration_seconds', 'Request duration')
error_count = Counter('genai_errors_total', 'Total errors')

@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    request_count.inc()
    
    start_time = time.time()
    try:
        response = await call_next(request)
        request_duration.observe(time.time() - start_time)
        return response
    except Exception as e:
        error_count.inc()
        raise

@app.get("/metrics")
async def metrics():
    return Response(generate_latest())
```

---

# Part 16: Evaluation and Observability

## RAG Evaluation Metrics

### Retrieval Metrics
```python
def calculate_retrieval_metrics(
    retrieved_docs: List[str],
    relevant_docs: List[str]
) -> Dict[str, float]:
    """Calculate precision, recall, F1"""
    
    retrieved_set = set(retrieved_docs)
    relevant_set = set(relevant_docs)
    
    true_positives = len(retrieved_set & relevant_set)
    
    precision = true_positives / len(retrieved_set) if retrieved_set else 0
    recall = true_positives / len(relevant_set) if relevant_set else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }
```

### Generation Metrics
```python
from langchain.evaluation import load_evaluator

# Faithfulness (does answer match context?)
faithfulness_evaluator = load_evaluator("labeled_criteria", criteria="faithfulness")

# Relevance (is answer relevant to question?)
relevance_evaluator = load_evaluator("relevance")

# Correctness (compared to ground truth)
def evaluate_answer(question: str, answer: str, ground_truth: str, context: str):
    """Comprehensive evaluation"""
    
    faithfulness = faithfulness_evaluator.evaluate_strings(
        prediction=answer,
        reference=context,
        input=question
    )
    
    relevance = relevance_evaluator.evaluate_strings(
        prediction=answer,
        input=question
    )
    
    # BLEU score for correctness
    from nltk.translate.bleu_score import sentence_bleu
    bleu = sentence_bleu([ground_truth.split()], answer.split())
    
    return {
        "faithfulness": faithfulness["score"],
        "relevance": relevance["score"],
        "bleu": bleu
    }
```

### LangSmith Tracing
```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your-key"
os.environ["LANGCHAIN_PROJECT"] = "production-rag"

# Automatic tracing of all LangChain calls
chain = prompt | llm | parser

# All invocations are traced
result = chain.invoke({"input": "test"})
# View in LangSmith dashboard
```

### A/B Testing
```python
class ABTest:
    """A/B test different RAG configurations"""
    
    def __init__(self):
        self.variant_a_results = []
        self.variant_b_results = []
    
    def run_test(self, query: str, user_id: str):
        """Route 50% to each variant"""
        
        variant = "A" if hash(user_id) % 2 == 0 else "B"
        
        if variant == "A":
            result = rag_system_a.query(query)
            self.variant_a_results.append(result)
        else:
            result = rag_system_b.query(query)
            self.variant_b_results.append(result)
        
        return result, variant
    
    def analyze_results(self):
        """Compare variants"""
        a_avg_time = sum(r["time"] for r in self.variant_a_results) / len(self.variant_a_results)
        b_avg_time = sum(r["time"] for r in self.variant_b_results) / len(self.variant_b_results)
        
        return {
            "variant_a_avg_time": a_avg_time,
            "variant_b_avg_time": b_avg_time,
            "winner": "A" if a_avg_time < b_avg_time else "B"
        }
```

---

# Part 17: Debugging and Optimization

## Common Issues and Solutions

### Issue 1: Slow Response Times
```python
# Solution: Parallel processing
import asyncio

async def parallel_processing(queries: List[str]):
    """Process multiple queries in parallel"""
    
    tasks = [llm.ainvoke(q) for q in queries]
    results = await asyncio.gather(*tasks)
    
    return results

# Solution: Streaming
async def stream_response(query: str):
    """Stream tokens as they're generated"""
    
    async for chunk in llm.astream(query):
        yield chunk.content
```

### Issue 2: High memory usage
```python
# Solution: Batch processing
def process_in_batches(documents: List[str], batch_size: int = 100):
    """Process documents in batches"""
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        embeddings = embedding_model.embed_documents(batch)
        vectorstore.add_embeddings(embeddings)
```

### Issue 3: Poor RAG quality
```python
# Debug retrieval
def debug_retrieval(query: str, vectorstore):
    """Analyze what's being retrieved"""
    
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=10)
    
    for i, (doc, score) in enumerate(docs_with_scores):
        print(f"\n--- Result {i+1} ---")
        print(f"Score: {score}")
        print(f"Content: {doc.page_content[:200]}")
        print(f"Metadata: {doc.metadata}")
```

### Issue 4: Token limit exceeded
```python
def smart_context_window(messages: List[dict], max_tokens: int = 4000):
    """Keep conversation within token limit"""
    
    encoding = tiktoken.encoding_for_model("gpt-4")
    
    # Always keep system message
    result = [messages[0]]
    current_tokens = len(encoding.encode(messages[0]["content"]))
    
    # Add messages from newest to oldest
    for msg in reversed(messages[1:]):
        tokens = len(encoding.encode(msg["content"]))
        
        if current_tokens + tokens <= max_tokens:
            result.insert(1, msg)  # Insert after system message
            current_tokens += tokens
        else:
            break
    
    return result
```

### Performance Profiling
```python
import cProfile
import pstats
from pstats import SortKey

def profile_rag_system():
    """Profile performance bottlenecks"""
    
    profiler = cProfile.Profile()
    profiler.enable()
    
    # Run your system
    result = rag_system.query("test query")
    
    profiler.disable()
    
    # Print stats
    stats = pstats.Stats(profiler)
    stats.sort_stats(SortKey.TIME)
    stats.print_stats(20)  # Top 20 slowest functions
```

### Cost Optimization
```python
class CostOptimizedRAG:
    """RAG with cost tracking and limits"""
    
    def __init__(self, daily_budget: float = 10.0):
        self.daily_budget = daily_budget
        self.daily_cost = 0.0
    
    def calculate_cost(self, tokens: int, model: str) -> float:
        """Calculate request cost"""
        
        costs = {
            "gpt-4": 0.03 / 1000,  # per token
            "gpt-3.5-turbo": 0.002 / 1000
        }
        
        return tokens * costs.get(model, 0)
    
    def query(self, question: str):
        """Query with cost tracking"""
        
        if self.daily_cost >= self.daily_budget:
            raise Exception("Daily budget exceeded")
        
        # Use cheaper model for simple queries
        if len(question.split()) < 10:
            model = "gpt-3.5-turbo"
        else:
            model = "gpt-4"
        
        result = llm.invoke(question)
        
        cost = self.calculate_cost(result.usage["total_tokens"], model)
        self.daily_cost += cost
        
        return result
```

---

## 📝 Key Takeaways

**Production:**
- ✅ Use microservices architecture for scalability
- ✅ Implement multi-level caching (memory, Redis, DB)
- ✅ Add circuit breakers for resilience
- ✅ Monitor with Prometheus/Grafana
- ✅ Rate limit to prevent abuse

**Evaluation:**
- ✅ Measure retrieval (precision, recall, F1)
- ✅ Measure generation (faithfulness, relevance, BLEU)
- ✅ Use LangSmith for tracing
- ✅ A/B test different configurations
- ✅ Set up regression testing

**Debugging:**
- ✅ Profile to find bottlenecks
- ✅ Use streaming for large outputs
- ✅ Batch process to save memory
- ✅ Track costs proactively
- ✅ Debug retrieval quality issues

---

**[Continue to Chapter 18: Real-World Projects →](./18_Projects.md)**

*[← Previous Chapter](./14_Production_RAG_Systems.md) | [Back to README](./README.md) | [Next Chapter →](./18_Projects.md)*
