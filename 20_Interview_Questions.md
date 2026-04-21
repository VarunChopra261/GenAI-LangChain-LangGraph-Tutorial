# Chapter 20: Interview Questions & Answers

*Comprehensive interview preparation for GenAI, LangChain, and LangGraph roles*

---

## Section 1: GenAI Fundamentals (25 Questions)

### Q1: What is a transformer and how does it work?

**Answer:**
A transformer is a neural network architecture based on the attention mechanism. Key components:

1. **Self-Attention**: Allows each token to attend to all other tokens, capturing relationships
2. **Multi-Head Attention**: Multiple attention mechanisms running in parallel
3. **Feed-Forward Networks**: Process each position independently
4. **Positional Encoding**: Adds sequence order information

The transformer processes all tokens in parallel (unlike RNNs which are sequential), making it much faster to train. The attention mechanism computes similarity scores between all token pairs, allowing the model to understand context.

**Example:**
```python
# Simplified attention
import numpy as np

def attention(Q, K, V):
    """Scaled dot-product attention"""
    d_k = Q.shape[-1]
    
    # Compute attention scores
    scores = np.matmul(Q, K.transpose()) / np.sqrt(d_k)
    
    # Softmax to get weights
    weights = softmax(scores)
    
    # Weighted sum of values
    output = np.matmul(weights, V)
    
    return output
```

---

### Q2: What are embeddings and why are they important?

**Answer:**
Embeddings are dense vector representations of text (or other data) in a continuous space where semantically similar items are close together.

**Why Important:**
1. **Semantic Search**: Find similar content by vector similarity
2. **Dimensionality Reduction**: Compress text into fixed-size vectors
3. **Transfer Learning**: Pre-trained embeddings capture general knowledge
4. **Downstream Tasks**: Used for classification, clustering, RAG

**Example:**
```python
from langchain.embeddings import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()

# Embed text
vec1 = embeddings.embed_query("artificial intelligence")
vec2 = embeddings.embed_query("machine learning")
vec3 = embeddings.embed_query("cooking recipes")

# vec1 and vec2 will be closer than vec1 and vec3
```

---

### Q3: Explain temperature, top-p, and how they affect generation.

**Answer:**

**Temperature** (0.0 to 2.0):
- Controls randomness in output
- Temperature = 0: Deterministic, always picks highest probability token
- Temperature = 1: Standard probability distribution
- Temperature > 1: More random, creative

**Top-p (Nucleus Sampling)** (0.0 to 1.0):
- Samples from tokens whose cumulative probability >= p
- top-p = 0.9: Consider tokens making up top 90% of probability mass
- Filters out unlikely tokens dynamically

**Combined Effect:**
```python
# High creativity
llm = ChatOpenAI(temperature=0.9, top_p=0.95)

# Balanced
llm = ChatOpenAI(temperature=0.7, top_p=0.9)

# Deterministic
llm = ChatOpenAI(temperature=0, top_p=1)
```

---

### Q4: What is the difference between tokens and words?

**Answer:**
**Words**: Human linguistic units separated by spaces
**Tokens**: Subword units that LLMs process

**Key Differences:**
1. One word can be multiple tokens: "unhappiness" → ["un", "happiness"]
2. Common words = 1 token: "the" → 1 token
3. Numbers/symbols can be tokens: "2023" might be 1 or 2 tokens

**Why Tokens Matter:**
- APIs charge per token (not word)
- Context windows measured in tokens
- Token count ≠ word count

**Example:**
```python
import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4")

text = "Hello, world!"
tokens = encoding.encode(text)
print(f"Words: {len(text.split())}")  # 2
print(f"Tokens: {len(tokens)}")        # 4
```

---

### Q5: What is few-shot learning in the context of LLMs?

**Answer:**
Few-shot learning is providing examples in the prompt to teach the model a task without fine-tuning.

**Types:**
1. **Zero-shot**: No examples, just instruction
2. **One-shot**: 1 example
3. **Few-shot**: Multiple examples (typically 2-10)

**Example:**
```python
prompt = """
Classify the sentiment as positive, negative, or neutral:

Text: "I love this product!" → Sentiment: positive
Text: "This is okay." → Sentiment: neutral
Text: "Waste of money." → Sentiment: negative

Text: "Best purchase ever!" → Sentiment:
"""

# Model learns the pattern from examples
```

---

## Section 2: LangChain (40 Questions)

### Q6: What problems does LangChain solve?

**Answer:**
LangChain provides a framework for building LLM applications by solving:

1. **Prompt Management**: Templates, examples, output parsing
2. **Chaining**: Combine multiple LLM calls and logic
3. **Memory**: Maintain conversation context
4. **Data Integration**: Connect to APIs, databases, files
5. **Agents**: Enable LLMs to use tools and make decisions
6. **Retrieval**: RAG implementations

**Example:**
```python
# Without LangChain
response1 = openai.ChatCompletion.create(...)
# Parse response1, format next prompt
response2 = openai.ChatCompletion.create(...)
# Manual memory management

# With LangChain
chain = prompt | llm | parser
result = chain.invoke({"input": "query"})
# Automatic prompt formation, memory, parsing
```

---

### Q7: Explain LCEL (LangChain Expression Language).

**Answer:**
LCEL is a declarative way to compose chains using the pipe operator `|`.

**Benefits:**
1. **Readable**: Clear data flow
2. **Streaming**: Automatic streaming support
3. **Async**: Built-in async support
4. **Parallel**: Automatic parallelization
5. **Fallbacks**: Easy error handling

**Example:**
```python
from langchain_core.runnables import RunnablePassthrough

# Sequential chain
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Parallel execution (automatic)
chain = (
    {"joke": joke_chain, "poem": poem_chain}
    | combine_prompt
    | llm
)
```

---

### Q8: What's the difference between LLM and ChatModel in LangChain?

**Answer:**

**LLM**: Text-in, text-out completion model
```python
from langchain.llms import OpenAI

llm = OpenAI()
llm("Complete this: The capital of France is")
# → " Paris"
```

**ChatModel**: Message-based interface
```python
from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

chat = ChatOpenAI()
chat([
    SystemMessage(content="You are helpful"),
    HumanMessage(content="Hi")
])
# → AIMessage(content="Hello! How can I help?")
```

**When to Use:**
- **LLM**: Simple completions, older models
- **ChatModel**: Conversations, role-based prompts, modern models (GPT-4, Claude)

---

### Q9: How does ConversationBufferMemory work?

**Answer:**
ConversationBufferMemory stores the complete conversation history in memory.

**How it Works:**
1. Stores all messages (user + AI)
2. Injects history into prompt automatically
3. Grows unbounded (can hit context limits)

**Example:**
```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

memory = ConversationBufferMemory()
chain = ConversationChain(llm=llm, memory=memory)

chain.predict(input="Hi, I'm Alice")
# Memory: {"history": "Human: Hi, I'm Alice\nAI: Hello Alice!"}

chain.predict(input="What's my name?")
# Model sees full history, knows name
```

**Limitations:**
- Can exceed context window
- Higher token costs
- Use ConversationBufferWindowMemory or ConversationSummaryMemory for long conversations

---

### Q10: What's the difference between Sequential Chain and LCEL pipe?

**Answer:**

**Sequential Chain**: Older, explicit chain definition
```python
from langchain.chains import SequentialChain

chain = SequentialChain(
    chains=[chain1, chain2, chain3],
    input_variables=["input"],
    output_variables=["output"]
)
```

**LCEL**: Modern, composable
```python
chain = chain1 | chain2 | chain3
```

**Advantages of LCEL:**
1. **Streaming**: Works out of the box
2. **Async**: Automatic with `ainvoke()`
3. **Batch**: Built-in batching
4. **Parallel**: Dict notation runs in parallel
5. **Fallbacks**: `.with_fallbacks()`
6. **Retries**: `.with_retry()`

**LCEL is recommended** for new projects.

---

## Section 3: LangGraph (30 Questions)

### Q11: When should you use LangGraph instead of simple chains?

**Answer:**
Use LangGraph when you need:

1. **Conditional Logic**: Different paths based on state
2. **Cycles/Loops**: Iterative refinement, retries
3. **Human-in-the-Loop**: Interrupt for human input
4. **Complex State**: Manage multi-step state
5. **Agent Workflows**: Multi-agent coordination

**Simple Chain:**
```python
# Linear: always same path
chain = prompt | llm | parser
```

**LangGraph:**
```python
# Conditional: path depends on state
workflow.add_conditional_edges(
    "process",
    should_continue,  # Function decides next node
    {
        "continue": "refine",
        "end": END
    }
)
```

---

### Q12: Explain state management in LangGraph.

**Answer:**
State in LangGraph is defined using TypedDict and automatically passed between nodes.

**Example:**
```python
from typing import TypedDict
from langgraph.graph import StateGraph

class State(TypedDict):
    input: str
    output: str
    iterations: int

def process_node(state: State) -> State:
    """Each node receives state, returns updated state"""
    return {
        **state,
        "output": f"Processed: {state['input']}",
        "iterations": state["iterations"] + 1
    }

workflow = StateGraph(State)
workflow.add_node("process", process_node)
```

**Key Points:**
- State is immutable (create new dict, don't modify)
- All nodes receive full state
- Return values merge with existing state
- Type hints ensure correctness

---

### Q13: How do checkpointing and persistence work in LangGraph?

**Answer:**
Checkpointing saves state at each step, enabling pause/resume and time-travel debugging.

**Implementation:**
```python
from langgraph.checkpoint.sqlite import SqliteSaver

# Create checkpointer
memory = SqliteSaver.from_conn_string("checkpoints.db")

# Compile with checkpointer
app = workflow.compile(checkpointer=memory)

# Run with thread ID
config = {"configurable": {"thread_id": "user-123"}}
result = app.invoke(inputs, config=config)

# Resume later
result = app.invoke(new_inputs, config=config)  # Continues from last state
```

**Use Cases:**
1. **Pause/Resume**: Long-running workflows
2. **Human-in-the-Loop**: Wait for human input
3. **Error Recovery**: Retry from last good state
4. **Debugging**: Inspect state at each step

---

## Section 4: RAG Systems (25 Questions)

### Q14: What is RAG and why is it important?

**Answer:**
Retrieval Augmented Generation (RAG) combines retrieval of relevant documents with LLM generation.

**Why Important:**
1. **Reduces Hallucinations**: Grounds responses in real data
2. **Up-to-date Information**: Access current data (not just training data)
3. **Domain-Specific**: Use company docs, not general knowledge
4. **Citable**: Can reference sources
5. **Cost-Effective**: Cheaper than fine-tuning

**Architecture:**
```
User Query
    ↓
Embed Query
    ↓
Search Vector DB → Retrieve Top K Documents
    ↓
Combine Query + Documents → LLM Prompt
    ↓
Generate Answer
```

---

### Q15: Explain different chunking strategies and when to use each.

**Answer:**

**1. Character Splitting**
```python
RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
```
- **Use**: General purpose, most common
- **Pros**: Respects sentence boundaries
- **Cons**: May split mid-sentence

**2. Token Splitting**
```python
TokenTextSplitter(chunk_size=512, chunk_overlap=50)
```
- **Use**: When context window is in tokens
- **Pros**: Exact token count
- **Cons**: May split mid-word

**3. Semantic Splitting**
```python
SemanticChunker(embeddings=embeddings)
```
- **Use**: When semantic coherence critical
- **Pros**: Chunks by topic
- **Cons**: Variable chunk sizes

**4. Document-Specific**
```python
HTMLHeaderTextSplitter()  # Split by HTML headers
MarkdownHeaderTextSplitter()  # Split by markdown headers
```
- **Use**: Structured documents
- **Pros**: Preserves structure
- **Cons**: Format-specific

---

### Q16: What is the difference between similarity search and MMR?

**Answer:**

**Similarity Search**: Returns most similar documents
```python
docs = vectorstore.similarity_search(query, k=5)
# May return very similar/redundant documents
```

**MMR (Maximal Marginal Relevance)**: Balances relevance and diversity
```python
docs = vectorstore.max_marginal_relevance_search(
    query,
    k=5,
    fetch_k=20,  # Fetch 20 candidates
    lambda_mult=0.5  # 0=diverse, 1=relevant
)
# Returns diverse set covering different aspects
```

**When to Use:**
- **Similarity Search**: General RAG, specific answers
- **MMR**: Research, comprehensive coverage, avoid redundancy

---

### Q17: How do you evaluate RAG system quality?

**Answer:**
Evaluate both retrieval and generation:

**Retrieval Metrics:**
1. **Precision**: What % of retrieved docs are relevant?
2. **Recall**: What % of relevant docs were retrieved?
3. **MRR (Mean Reciprocal Rank)**: Position of first relevant doc

**Generation Metrics:**
1. **Faithfulness**: Does answer match retrieved context?
2. **Answer Relevance**: Is answer relevant to question?
3. **Context Precision**: Are retrieved docs actually needed?

**Example:**
```python
from langchain.evaluation import load_evaluator

# Faithfulness
faithfulness_evaluator = load_evaluator("labeled_criteria", criteria="faithfulness")

result = faithfulness_evaluator.evaluate_strings(
    prediction=answer,
    reference=context,
    input=question
)
print(result["score"])  # 0-1
```

**Frameworks:**
- RAGAS (RAG Assessment)
- TruLens
- LangSmith

---

## Section 5: Production Systems (25 Questions)

### Q18: How do you optimize LLM costs in production?

**Answer:**
Multiple strategies:

**1. Model Selection**
```python
# Use cheaper models for simple queries
def select_model(query: str):
    if len(query.split()) < 10:
        return "gpt-3.5-turbo"  # $0.002/1K tokens
    return "gpt-4"  # $0.03/1K tokens
```

**2. Caching**
```python
# Cache identical queries
@cache(ttl=3600)
def query_llm(prompt: str):
    return llm.invoke(prompt)
```

**3. Prompt Compression**
```python
# Remove unnecessary tokens
def compress_prompt(prompt: str):
    # Remove extra whitespace
    prompt = " ".join(prompt.split())
    # Use abbreviations
    prompt = prompt.replace("Summarize the following", "Summarize:")
    return prompt
```

**4. Output Limiting**
```python
llm = ChatOpenAI(max_tokens=100)  # Limit response length
```

**5. Batch Processing**
```python
# Process multiple queries in one call
results = llm.batch([query1, query2, query3])
```

---

### Q19: Explain different caching strategies for RAG systems.

**Answer:**

**1. Query Caching**: Cache exact queries
```python
@lru_cache(maxsize=1000)
def query(question: str):
    return rag_chain.invoke(question)
```

**2. Embedding Caching**: Cache embeddings
```python
class CachedEmbeddings:
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.cache = {}
    
    def embed_query(self, text: str):
        if text in self.cache:
            return self.cache[text]
        
        embedding = self.embeddings.embed_query(text)
        self.cache[text] = embedding
        return embedding
```

**3. Retrieval Caching**: Cache retrieved documents
```python
class CachedRetriever:
    def get_relevant_documents(self, query: str):
        cache_key = hash(query)
        if cache_key in redis:
            return redis.get(cache_key)
        
        docs = self.retriever.get_relevant_documents(query)
        redis.set(cache_key, docs, ex=3600)
        return docs
```

**4. Response Caching**: Cache full responses
```python
# Redis cache
key = f"response:{hash(query)}"
cached = redis.get(key)
if cached:
    return cached
```

---

### Q20: How do you handle rate limiting with LLM APIs?

**Answer:**

**1. Built-in Retry**
```python
from langchain.llms import OpenAI

llm = OpenAI(
    max_retries=3,
    request_timeout=60
)
```

**2. Custom Rate Limiter**
```python
import time
from collections import deque

class RateLimiter:
    def __init__(self, max_requests: int, time_window: int):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = deque()
    
    def acquire(self):
        now = time.time()
        
        # Remove old requests
        while self.requests and self.requests[0] < now - self.time_window:
            self.requests.popleft()
        
        # Wait if at limit
        if len(self.requests) >= self.max_requests:
            sleep_time = self.time_window - (now - self.requests[0])
            time.sleep(sleep_time)
        
        self.requests.append(now)

rate_limiter = RateLimiter(max_requests=60, time_window=60)  # 60/min

def query_with_rate_limit(prompt: str):
    rate_limiter.acquire()
    return llm.invoke(prompt)
```

**3. Token Bucket**
```python
class TokenBucket:
    def __init__(self, rate: float, capacity: int):
        self.rate = rate  # tokens per second
        self.capacity = capacity
        self.tokens = capacity
        self.last_update = time.time()
    
    def consume(self, tokens: int = 1):
        now = time.time()
        # Refill tokens
        self.tokens = min(
            self.capacity,
            self.tokens + (now - self.last_update) * self.rate
        )
        self.last_update = now
        
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False
```

---

## Section 6: System Design (25 Questions)

### Q21: Design a production RAG system for a company with 10,000 documents.

**Answer:**

**Architecture:**
```
┌─────────────────┐
│  Load Balancer  │
└────────┬────────┘
         ↓
┌─────────────────────────┐
│   API Gateway (FastAPI) │
│   - Auth                │
│   - Rate Limiting       │
└────────┬────────────────┘
         ↓
┌────────┴────────┐
│                 │
↓                 ↓
┌──────────┐  ┌──────────┐
│ Query    │  │ Index    │
│ Service  │  │ Service  │
└────┬─────┘  └────┬─────┘
     ↓             ↓
┌────────────────────────┐
│  Shared Services       │
│  - Redis Cache         │
│  - Pinecone Vector DB  │
│  - PostgreSQL Metadata │
└────────────────────────┘
```

**Key Components:**

1. **Document Ingestion**
```python
# Index service
class IndexService:
    async def ingest(self, docs: List[Document]):
        # 1. Extract text
        texts = [self.extract_text(doc) for doc in docs]
        
        # 2. Chunk
        chunks = self.text_splitter.split_documents(texts)
        
        # 3. Generate embeddings (batch)
        embeddings = await self.embeddings.aembed_documents([c.page_content for c in chunks])
        
        # 4. Store in vector DB
        await self.vectorstore.aadd_embeddings(embeddings, chunks)
        
        # 5. Store metadata in PostgreSQL
        await self.db.store_metadata(chunks)
```

2. **Query Pipeline**
```python
class QueryService:
    async def query(self, question: str, user_id: str):
        # 1. Check cache
        cached = await self.cache.get(question)
        if cached:
            return cached
        
        # 2. Retrieve documents
        docs = await self.vectorstore.asimilarity_search(question, k=5)
        
        # 3. Generate answer
        answer = await self.llm.ainvoke(
            self.prompt.format(context=docs, question=question)
        )
        
        # 4. Cache result
        await self.cache.set(question, answer, ttl=3600)
        
        # 5. Log for analytics
        await self.analytics.log(user_id, question, answer)
        
        return answer
```

3. **Scaling Considerations**
- Horizontal scaling: Multiple API instances
- Vector DB: Pinecone (managed, auto-scales)
- Cache: Redis cluster for high throughput
- Async throughout for concurrency

---

### Q22: How would you add multi-tenancy to a RAG system?

**Answer:**

**Approach 1: Namespace Isolation** (Recommended)
```python
class MultiTenantRAG:
    def __init__(self):
        self.vectorstore = Pinecone(index_name="shared")
    
    def get_tenant_retriever(self, tenant_id: str):
        """Isolated namespace per tenant"""
        return self.vectorstore.as_retriever(
            search_kwargs={
                "namespace": tenant_id,  # Isolates data
                "k": 5
            }
        )
    
    async def query(self, question: str, tenant_id: str):
        retriever = self.get_tenant_retriever(tenant_id)
        docs = await retriever.aget_relevant_documents(question)
        
        # Generate answer (only sees tenant's docs)
        return await self.llm.ainvoke(
            self.prompt.format(context=docs, question=question)
        )
```

**Approach 2: Metadata Filtering**
```python
def query_with_metadata_filter(question: str, tenant_id: str):
    """Filter by tenant_id metadata"""
    docs = vectorstore.similarity_search(
        question,
        k=5,
        filter={"tenant_id": tenant_id}  # Only tenant's docs
    )
```

**Approach 3: Separate Indexes** (Most isolated)
```python
def get_tenant_index(tenant_id: str):
    """Dedicated index per tenant"""
    return Pinecone(index_name=f"tenant-{tenant_id}")
```

**Cost-Benefit:**
- Namespace: Best balance (one index, isolated data)
- Metadata: Cheapest (one index, filtered)
- Separate Indexes: Most isolated (higher cost)

---

## Section 7: Debugging & Optimization (20 Questions)

### Q23: How do you debug when RAG returns irrelevant answers?

**Answer:**
Systematic debugging process:

**Step 1: Check Retrieval**
```python
def debug_retrieval(query: str):
    """See what's being retrieved"""
    docs = vectorstore.similarity_search_with_score(query, k=10)
    
    for doc, score in docs:
        print(f"\nScore: {score}")
        print(f"Content: {doc.page_content[:200]}")
        print(f"Metadata: {doc.metadata}")
    
    # Are relevant docs in top results?
    # Are scores too low?
```

**Step 2: Check Chunks**
```python
# Are chunks too small/large?
chunks = text_splitter.split_text(document)
print(f"Chunk sizes: {[len(c) for c in chunks]}")
print(f"Sample chunk: {chunks[0]}")

# Try different chunk sizes: 500, 1000, 2000
```

**Step 3: Check Embeddings**
```python
# Are similar queries producing similar embeddings?
emb1 = embeddings.embed_query("What is AI?")
emb2 = embeddings.embed_query("Artificial intelligence explained")

similarity = cosine_similarity([emb1], [emb2])[0][0]
print(f"Similarity: {similarity}")  # Should be > 0.8
```

**Step 4: Check Prompt**
```python
# Is prompt giving enough context?
print(prompt.format(context=docs, question=query))

# Try different prompt templates
```

**Common Fixes:**
1. **Bad retrieval** → Adjust chunk size, use MMR, rerank
2. **Good retrieval, bad answer** → Improve prompt
3. **Inconsistent** → Reduce temperature
4. **Missing info** → Add more documents

---

### Q24: How do you optimize latency in a RAG system?

**Answer:**
Multiple optimization strategies:

**1. Parallel Retrieval + Generation**
```python
import asyncio

async def optimized_rag(query: str):
    # Start both in parallel
    retrieval_task = vectorstore.asimilarity_search(query)
    rewrite_task = llm.ainvoke(f"Rewrite for search: {query}")
    
    docs, rewritten = await asyncio.gather(retrieval_task, rewrite_task)
    
    # Generate answer
    return await llm.ainvoke(prompt.format(context=docs, question=query))
```

**2. Streaming**
```python
async def stream_response(query: str):
    """Stream tokens as generated"""
    docs = await vectorstore.asimilarity_search(query)
    
    async for chunk in llm.astream(prompt.format(context=docs, question=query)):
        yield chunk.content  # User sees response immediately
```

**3. Caching**
```python
# Cache embeddings
embedding_cache = {}

def embed_with_cache(text: str):
    if text in embedding_cache:
        return embedding_cache[text]
    
    emb = embeddings.embed_query(text)
    embedding_cache[text] = emb
    return emb
```

**4. Index Optimization**
```python
# Use faster index (FAISS HNSW)
from langchain.vectorstores import FAISS

vectorstore = FAISS.from_documents(
    docs,
    embeddings,
    index_type="HNSW"  # Faster than flat index
)
```

**5. Reduce Retrieved Documents**
```python
# Fewer docs = faster generation
docs = vectorstore.similarity_search(query, k=3)  # Instead of k=10
```

**Typical Improvements:**
- Parallel: 30-50% faster
- Streaming: Perceived latency → 0
- Caching: 90% faster for cached queries
- HNSW index: 10x faster for large datasets

---

## Section 8: Advanced Topics (20 Questions)

### Q25: Explain the difference between ReAct and Plan-and-Execute agents.

**Answer:**

**ReAct**: Iterative reasoning + acting
```python
# Loop:
while not done:
    thought = llm("What should I do?")  # Reasoning
    action = llm("What action?")         # Acting
    observation = execute(action)
    # Repeat until done
```
- **Pros**: Flexible, adapts based on observations
- **Cons**: Can be inefficient (many LLM calls)

**Plan-and-Execute**: Plan first, then execute
```python
# 1. Planning phase
plan = llm("Create a plan to answer this question")
steps = parse_plan(plan)  # ["Step 1: Search X", "Step 2: Calculate Y"]

# 2. Execution phase
for step in steps:
    result = execute(step)
    results.append(result)

# 3. Synthesis
answer = llm(f"Synthesize: {results}")
```
- **Pros**: Fewer LLM calls, more efficient
- **Cons**: Less flexible, can't adapt plan

**When to Use:**
- **ReAct**: Unknown complexity, need flexibility
- **Plan-and-Execute**: Well-defined problem, predictable steps

---

## 📝 Practice Questions

### System Design Questions
1. Design a chatbot for customer support with escalation
2. Design a document Q&A system for a law firm
3. Design a code search system for GitHub repos
4. Design a multi-lingual RAG system
5. Design a real-time fact-checking system

### Coding Questions
1. Implement a custom retriever with reranking
2. Build an agent that can browse the web
3. Create a RAG system with hybrid search (vector + keyword)
4. Implement conversation summarization with memory
5. Build a tool that executes Python code safely

### Debugging Questions
1. RAG system returns outdated information - why?
2. Agent gets stuck in infinite loop - how to fix?
3. High API costs - how to optimize?
4. Memory overflow with long conversations - solution?
5. Poor retrieval quality - debugging steps?

---

## 🎯 Key Interview Tips

1. **Understand Trade-offs**: Every design has trade-offs (latency vs accuracy, cost vs quality)
2. **Ask Clarifying Questions**: Scope, scale, latency requirements, budget
3. **Start Simple**: Begin with basic architecture, then add complexity
4. **Think Production**: Consider monitoring, errors, scaling
5. **Use Numbers**: "This will handle 1000 QPS with <100ms p95 latency"
6. **Know Your Tools**: When to use chain vs graph vs agent
7. **Recent Knowledge**: Stay updated on latest models, techniques
8. **Practical Experience**: Build projects, understand real issues

---

**[🎉 Congratulations! You've completed the tutorial! 🎉](./README.md)**

*[← Previous Chapter](./19_System_Design.md) | [Back to README](./README.md)*

---

## What's Next?

1. **Build Projects**: Implement the 6 projects from Chapter 18
2. **Practice**: Solve the 100+ exercises (coming in Exercises.md)
3. **Deep Dive**: Study LangChain/LangGraph source code
4. **Stay Current**: Follow AI/LLM news, new models, papers
5. **Contribute**: Open source contributions to LangChain/LangGraph
6. **Connect**: Join communities (LangChain Discord, AI Twitter, Reddit)

**You're now equipped to build production-grade GenAI systems! 🚀**
