# Chapter 14: Production RAG Systems

## 🎯 Learning Objectives

- Advanced RAG architectures
- Self-RAG and Corrective RAG (CRAG)
- Adaptive RAG patterns
- Query transformation techniques
- Multi-hop reasoning
- Production deployment patterns
- RAG evaluation strategies

---

## 1. Advanced RAG Architectures

### Basic RAG (What We've Built)
```
Query → Retrieve → Generate → Answer
```

### Problems with Basic RAG:
❌ Retrieves irrelevant documents  
❌ No quality checking  
❌ Can't handle complex multi-step queries  
❌ No fallback when retrieval fails  

---

## 2. Query Transformation

### 2.1 Query Rewriting

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

def rewrite_query(original_query: str) -> str:
    """Rewrite query for better retrieval"""
    
    llm = ChatOpenAI(model="gpt-4", temperature=0)
    
    prompt = ChatPromptTemplate.from_template("""
    Rewrite this query to be more specific and effective for document retrieval:
    
    Original: {query}
    
    Rewritten query:""")
    
    chain = prompt | llm
    rewritten = chain.invoke({"query": original_query})
    
    return rewritten.content

# Example
original = "How do I use it?"
rewritten = rewrite_query(original)
print(f"Original: {original}")
print(f"Rewritten: {rewritten}")
# Output: "How do I use the LangChain framework for building LLM applications?"
```

### 2.2 Multi-Query Generation

```python
def generate_multiple_queries(query: str, n: int = 3) -> List[str]:
    """Generate multiple perspectives of the same query"""
    
    llm = ChatOpenAI(model="gpt-4")
    
    prompt = f"""Generate {n} different versions of this question that could retrieve relevant information:

Original question: {query}

Provide {n} alternative versions:"""
    
    response = llm.predict(prompt)
    queries = [q.strip() for q in response.split("\n") if q.strip()]
    
    return queries[:n]

# Usage
multi_queries = generate_multiple_queries("What is machine learning?")
# Returns:
# 1. "What is the definition of machine learning?"
# 2. "How does machine learning work?"
# 3. "What are the key concepts in ML?"
```

### 2.3 HyDE (Hypothetical Document Embeddings)

```python
def hyde_retrieval(query: str, vectorstore, llm):
    """Generate hypothetical answer, then search for similar documents"""
    
    # Step 1: Generate hypothetical answer
    prompt = f"""Answer this question in detail:

{query}

Detailed answer:"""
    
    hypothetical_answer = llm.predict(prompt)
    
    # Step 2: Use hypothetical answer to find real documents
    results = vectorstore.similarity_search(hypothetical_answer, k=5)
    
    return results

# HyDE often retrieves better results than searching with the query directly
```

---

## 3. Self-RAG (Self-Reflective RAG)

```python
from typing import Dict, List
from enum import Enum

class RetrievalNeed(Enum):
    YES = "yes"
    NO = "no"
    UNCLEAR = "unclear"

class RelevanceScore(Enum):
    RELEVANT = "relevant"
    IRRELEVANT = "irrelevant"

class SelfRAG:
    """RAG with self-reflection and quality checking"""
    
    def __init__(self, llm, vectorstore):
        self.llm = llm
        self.vectorstore = vectorstore
    
    def assess_retrieval_need(self, query: str) -> RetrievalNeed:
        """Decide if retrieval is needed"""
        
        prompt = f"""Does this question require external knowledge to answer?

Question: {query}

Answer with only: YES, NO, or UNCLEAR"""
        
        response = self.llm.predict(prompt).strip().upper()
        
        if "YES" in response:
            return RetrievalNeed.YES
        elif "NO" in response:
            return RetrievalNeed.NO
        else:
            return RetrievalNeed.UNCLEAR
    
    def assess_relevance(self, query: str, document: str) -> RelevanceScore:
        """Check if retrieved document is relevant"""
        
        prompt = f"""Is this document relevant to answering the question?

Question: {query}

Document: {document}

Answer with only: RELEVANT or IRRELEVANT"""
        
        response = self.llm.predict(prompt).strip().upper()
        
        return RelevanceScore.RELEVANT if "RELEVANT" in response else RelevanceScore.IRRELEVANT
    
    def generate_answer(self, query: str, documents: List[str]) -> str:
        """Generate answer from documents"""
        
        context = "\n\n".join(documents)
        
        prompt = f"""Answer the question based on this context:

Context:
{context}

Question: {query}

Answer:"""
        
        return self.llm.predict(prompt)
    
    def verify_answer(self, query: str, answer: str, documents: List[str]) -> bool:
        """Verify if answer is supported by documents"""
        
        context = "\n\n".join(documents)
        
        prompt = f"""Is this answer fully supported by the provided context?

Context:
{context}

Answer: {answer}

Respond with only: YES or NO"""
        
        response = self.llm.predict(prompt).strip().upper()
        return "YES" in response
    
    def query(self, question: str) -> Dict:
        """Full Self-RAG pipeline"""
        
        # Step 1: Assess if retrieval needed
        need_retrieval = self.assess_retrieval_need(question)
        
        if need_retrieval == RetrievalNeed.NO:
            answer = self.llm.predict(question)
            return {
                "answer": answer,
                "retrieval_used": False,
                "documents": []
            }
        
        # Step 2: Retrieve documents
        docs = self.vectorstore.similarity_search(question, k=5)
        
        # Step 3: Filter relevant documents
        relevant_docs = []
        for doc in docs:
            if self.assess_relevance(question, doc.page_content) == RelevanceScore.RELEVANT:
                relevant_docs.append(doc.page_content)
        
        if not relevant_docs:
            return {
                "answer": "I don't have enough relevant information to answer this question.",
                "retrieval_used": True,
                "documents": [],
                "issue": "No relevant documents found"
            }
        
        # Step 4: Generate answer
        answer = self.generate_answer(question, relevant_docs)
        
        # Step 5: Verify answer
        is_supported = self.verify_answer(question, answer, relevant_docs)
        
        return {
            "answer": answer,
            "retrieval_used": True,
            "documents": relevant_docs,
            "verified": is_supported
        }

# Usage
self_rag = SelfRAG(llm=ChatOpenAI(model="gpt-4"), vectorstore=vectorstore)
result = self_rag.query("What is the capital of France?")
print(result)
```

---

## 4. Corrective RAG (CRAG)

```python
class CorrectiveRAG:
    """RAG that corrects itself when retrieval is poor"""
    
    def __init__(self, llm, vectorstore):
        self.llm = llm
        self.vectorstore = vectorstore
    
    def evaluate_retrieval_quality(self, query: str, documents: List[str]) -> float:
        """Score retrieval quality (0-1)"""
        
        if not documents:
            return 0.0
        
        prompt = f"""Rate how well these documents answer the question (0-10):

Question: {query}

Documents:
{' '.join(documents[:2])}

Score (0-10):"""
        
        try:
            score = float(self.llm.predict(prompt).strip())
            return min(max(score / 10, 0), 1)
        except:
            return 0.5
    
    def web_search_fallback(self, query: str) -> List[str]:
        """Fallback to web search if retrieval poor"""
        # Simulated - integrate real search API
        return [f"Web result for: {query}"]
    
    def query(self, question: str) -> Dict:
        """CRAG pipeline with correction"""
        
        # Step 1: Initial retrieval
        docs = self.vectorstore.similarity_search(question, k=5)
        doc_texts = [d.page_content for d in docs]
        
        # Step 2: Evaluate quality
        quality_score = self.evaluate_retrieval_quality(question, doc_texts)
        
        # Step 3: Decide on correction strategy
        if quality_score > 0.7:
            # Good retrieval - use as is
            strategy = "use_retrieved"
            final_docs = doc_texts
            
        elif quality_score > 0.3:
            # Medium quality - combine with web search
            strategy = "augment_with_web"
            web_results = self.web_search_fallback(question)
            final_docs = doc_texts + web_results
            
        else:
            # Poor retrieval - rely on web search
            strategy = "web_only"
            final_docs = self.web_search_fallback(question)
        
        # Step 4: Generate answer
        context = "\n\n".join(final_docs)
        prompt = f"""Answer based on this information:

{context}

Question: {question}

Answer:"""
        
        answer = self.llm.predict(prompt)
        
        return {
            "answer": answer,
            "strategy": strategy,
            "quality_score": quality_score,
            "documents_used": len(final_docs)
        }

# Usage
crag = CorrectiveRAG(llm, vectorstore)
result = crag.query("Latest AI news")
print(f"Strategy: {result['strategy']}, Quality: {result['quality_score']}")
```

---

## 5. Adaptive RAG

```python
class AdaptiveRAG:
    """Chooses RAG strategy based on query complexity"""
    
    def __init__(self, llm, vectorstore):
        self.llm = llm
        self.vectorstore = vectorstore
        self.simple_rag = SimpleRAG(llm, vectorstore)
        self.self_rag = SelfRAG(llm, vectorstore)
        self.crag = CorrectiveRAG(llm, vectorstore)
    
    def classify_query_complexity(self, query: str) -> str:
        """Classify query as simple, medium, or complex"""
        
        prompt = f"""Classify this query's complexity:

Query: {query}

Respond with only: SIMPLE, MEDIUM, or COMPLEX

SIMPLE: Direct factual question
MEDIUM: Requires some reasoning
COMPLEX: Multi-step or ambiguous"""
        
        response = self.llm.predict(prompt).strip().upper()
        
        if "SIMPLE" in response:
            return "simple"
        elif "COMPLEX" in response:
            return "complex"
        else:
            return "medium"
    
    def query(self, question: str) -> Dict:
        """Route to appropriate RAG system"""
        
        complexity = self.classify_query_complexity(question)
        
        if complexity == "simple":
            result = self.simple_rag.query(question)
            system = "SimpleRAG"
        elif complexity == "medium":
            result = self.crag.query(question)
            system = "CorrectiveRAG"
        else:
            result = self.self_rag.query(question)
            system = "SelfRAG"
        
        result["system_used"] = system
        result["complexity"] = complexity
        
        return result

# Usage
adaptive_rag = AdaptiveRAG(llm, vectorstore)

queries = [
    "What is 2+2?",  # Simple
    "Explain machine learning",  # Medium
    "Compare the economic impacts of AI across various industries"  # Complex
]

for q in queries:
    result = adaptive_rag.query(q)
    print(f"Query: {q}")
    print(f"  System: {result['system_used']}, Complexity: {result['complexity']}\n")
```

---

## 6. Multi-Hop RAG

```python
class MultiHopRAG:
    """RAG that can perform multiple retrieval steps"""
    
    def __init__(self, llm, vectorstore):
        self.llm = llm
        self.vectorstore = vectorstore
    
    def decompose_question(self, question: str) -> List[str]:
        """Break complex question into sub-questions"""
        
        prompt = f"""Break this question into simpler sub-questions:

Question: {question}

Sub-questions (one per line):"""
        
        response = self.llm.predict(prompt)
        sub_questions = [q.strip() for q in response.split("\n") if q.strip()]
        
        return sub_questions
    
    def answer_sub_question(self, sub_q: str) -> str:
        """Answer a single sub-question"""
        
        docs = self.vectorstore.similarity_search(sub_q, k=3)
        context = "\n".join([d.page_content for d in docs])
        
        prompt = f"""Answer this question:

Context: {context}

Question: {sub_q}

Answer:"""
        
        return self.llm.predict(prompt)
    
    def synthesize_final_answer(self, original_q: str, sub_answers: Dict[str, str]) -> str:
        """Combine sub-answers into final answer"""
        
        sub_qa_text = "\n\n".join([
            f"Q: {q}\nA: {a}"
            for q, a in sub_answers.items()
        ])
        
        prompt = f"""Given these sub-answers, answer the original question:

Sub-QA:
{sub_qa_text}

Original question: {original_q}

Final comprehensive answer:"""
        
        return self.llm.predict(prompt)
    
    def query(self, question: str) -> Dict:
        """Multi-hop RAG pipeline"""
        
        # Step 1: Decompose
        sub_questions = self.decompose_question(question)
        
        # Step 2: Answer each sub-question
        sub_answers = {}
        for sub_q in sub_questions:
            sub_answers[sub_q] = self.answer_sub_question(sub_q)
        
        # Step 3: Synthesize final answer
        final_answer = self.synthesize_final_answer(question, sub_answers)
        
        return {
            "answer": final_answer,
            "sub_questions": sub_questions,
            "sub_answers": sub_answers,
            "hops": len(sub_questions)
        }

# Usage
multi_hop = MultiHopRAG(llm, vectorstore)
result = multi_hop.query(
    "Compare the AI strategies of Google and Microsoft, "
    "and predict which will be more successful in enterprise markets"
)
print(f"Answer: {result['answer']}")
print(f"Required {result['hops']} reasoning hops")
```

---

## 7. Production Deployment

### 7.1 Complete Production RAG System

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging

#  Initialize FastAPI
app = FastAPI(title="Production RAG API")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QueryRequest(BaseModel):
    question: str
    user_id: str
    max_docs: int = 5

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict]
    confidence: float
    processing_time: float

class ProductionRAGSystem:
    """Production-ready RAG with all optimizations"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = self._initialize_vectorstore()
        self.cache = {}
        self.metrics = {"queries": 0, "errors": 0}
    
    def _initialize_vectorstore(self):
        """Initialize vector store with connection pooling"""
        return Chroma(
            persist_directory="./prod_db",
            embedding_function=self.embeddings
        )
    
    async def query(self, request: QueryRequest) -> QueryResponse:
        """Process query with full production features"""
        import time
        import hashlib
        
        start_time = time.time()
        self.metrics["queries"] += 1
        
        try:
            # Check cache
            cache_key = hashlib.md5(
                f"{request.question}{request.max_docs}".encode()
            ).hexdigest()
            
            if cache_key in self.cache:
                logger.info(f"Cache hit for user {request.user_id}")
                return self.cache[cache_key]
            
            # Query transformation
            rewritten_query = rewrite_query(request.question)
            
            # Retrieval
            docs = self.vectorstore.similarity_search(
                rewritten_query,
                k=request.max_docs
            )
            
            # Generate answer
            context = "\n\n".join([d.page_content for d in docs])
            answer = self.llm.predict(f"Context: {context}\n\nQuestion: {request.question}\n\nAnswer:")
            
            # Calculate confidence (simplified)
            confidence = min(len(docs) / request.max_docs, 1.0)
            
            # Prepare response
            response = QueryResponse(
                answer=answer,
                sources=[{"content": d.page_content[:200], "metadata": d.metadata} for d in docs],
                confidence=confidence,
                processing_time=time.time() - start_time
            )
            
            # Cache result
            self.cache[cache_key] = response
            
            logger.info(f"Query processed for user {request.user_id} in {response.processing_time:.2f}s")
            
            return response
            
        except Exception as e:
            self.metrics["errors"] += 1
            logger.error(f"Error processing query: {e}")
            raise HTTPException(status_code=500, detail=str(e))

# Initialize system
rag_system = ProductionRAGSystem()

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """API endpoint for questions"""
    return await rag_system.query(request)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "metrics": rag_system.metrics
    }

# Run with: uvicorn main:app --reload
```

---

## 📝 Key Takeaways

- ✅ Query transformation improves retrieval quality
- ✅ Self-RAG adds reflection and verification
- ✅ CRAG corrects poor retrieval with fallbacks
- ✅ Adaptive RAG chooses strategy based on complexity
- ✅ Multi-hop RAG handles complex reasoning
- ✅ Production systems need caching, monitoring, error handling
- ✅ FastAPI enables production deployment

---

**[Continue to Chapter 15: Production GenAI Systems →](./15_Production_Systems.md)**

*[← Previous Chapter](./13_Vector_Databases.md) | [Back to README](./README.md) | [Next Chapter →](./15_Production_Systems.md)*
