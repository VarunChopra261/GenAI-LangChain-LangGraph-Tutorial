# Chapter 5: Prompts and Chains

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- Advanced prompt engineering techniques
- Prompt templates and composition
- Chain types: Sequential, Parallel, Conditional
- LCEL (LangChain Expression Language) in depth
- Building complex multi-step workflows
- Error handling in chains
- Debugging and monitoring chains
- Real-world chain patterns

---

## 1. Advanced Prompt Engineering

### 1.1 Prompt Structure Best Practices

**Anatomy of an Effective Prompt:**

```
┌─────────────────────────────────────────┐
│         EFFECTIVE PROMPT STRUCTURE      │
├─────────────────────────────────────────┤
│                                         │
│  1. ROLE/CONTEXT                        │
│     "You are an expert data analyst"    │
│                                         │
│  2. TASK                                │
│     "Analyze the following data"        │
│                                         │
│  3. CONSTRAINTS                         │
│     "Use only statistical methods"      │
│                                         │
│  4. FORMAT                              │
│     "Return as JSON with keys: ..."     │
│                                         │
│  5. EXAMPLES (if needed)                │
│     "Example: {...}"                    │
│                                         │
└─────────────────────────────────────────┘
```

#### Example: Good vs Bad Prompts

**❌ Bad Prompt:**
```python
prompt = "Analyze this data: {data}"
```

**✅ Good Prompt:**
```python
prompt = """You are an expert data analyst with 10 years of experience.

TASK: Analyze the following sales data and identify trends.

CONSTRAINTS:
- Focus on year-over-year growth
- Identify seasonal patterns
- Flag any anomalies

OUTPUT FORMAT:
Return a JSON object with keys: trend, seasonality, anomalies, summary

DATA:
{data}

ANALYSIS:"""
```

### 1.2 Few-Shot Learning

Provide examples to guide the model.

```python
from langchain.prompts import FewShotChatMessagePromptTemplate, ChatPromptTemplate

# Define examples
examples = [
    {
        "input": "I'm feeling really happy today!",
        "output": "Sentiment: Positive\nEmotion: Joy\nIntensity: High"
    },
    {
        "input": "This is okay, nothing special.",
        "output": "Sentiment: Neutral\nEmotion: Indifference\nIntensity: Low"
    },
    {
        "input": "I'm frustrated with this situation.",
        "output": "Sentiment: Negative\nEmotion: Frustration\nIntensity: Medium"
    }
]

# Example prompt template
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}")
])

# Few-shot prompt
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples
)

# Final prompt
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "Analyze the sentiment, emotion, and intensity of user messages."),
    few_shot_prompt,
    ("human", "{input}")
])

# Use it
from langchain_openai import ChatOpenAI
from langchain.schema import StrOutputParser

chain = final_prompt | ChatOpenAI() | StrOutputParser()
result = chain.invoke({"input": "I'm absolutely thrilled about this opportunity!"})
print(result)
```

### 1.3 Chain-of-Thought Prompting

Ask the model to reason step-by-step.

```python
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# Chain-of-thought prompt
cot_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Always think step-by-step."),
    ("human", """{question}

Let's approach this systematically:
1. Understand the problem
2. Break it down
3. Solve each part
4. Combine for final answer

Step-by-step reasoning:""")
])

llm = ChatOpenAI(model="gpt-4", temperature=0)
chain = cot_prompt | llm

result = chain.invoke({
    "question": "If a train travels 120 km in 2 hours, then stops for 30 minutes, then travels another 90 km in 1.5 hours, what is its average speed for the entire journey?"
})

print(result.content)
# Output will show step-by-step reasoning:
# 1. Total distance = 120 + 90 = 210 km
# 2. Total time = 2 + 0.5 + 1.5 = 4 hours
# 3. Average speed = 210 / 4 = 52.5 km/h
```

### 1.4 Self-Consistency

Generate multiple reasoning paths and choose the most common answer.

```python
import asyncio
from collections import Counter

async def self_consistency_chain(question: str, num_samples: int = 5):
    """Generate multiple answers and pick most common"""
    llm = ChatOpenAI(model="gpt-4", temperature=0.7)  # Higher temp for variety
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Solve this problem step-by-step."),
        ("human", "{question}\n\nFinal numerical answer:")
    ])
    
    chain = prompt | llm | StrOutputParser()
    
    # Generate multiple solutions
    tasks = [chain.ainvoke({"question": question}) for _ in range(num_samples)]
    responses = await asyncio.gather(*tasks)
    
    # Extract final answers (simplified - would need better parsing)
    answers = [r.strip().split()[-1] for r in responses]
    
    # Find most common
    most_common = Counter(answers).most_common(1)[0]
    
    return {
        "all_answers": answers,
        "most_common": most_common[0],
        "confidence": most_common[1] / num_samples
    }

# Usage
question = "What is 25% of 240?"
# result = asyncio.run(self_consistency_chain(question))
# print(f"Answer: {result['most_common']} (confidence: {result['confidence']})")
```

### 1.5 ReAct (Reasoning + Acting)

Combine reasoning with tool use.

```python
react_prompt = """Answer the following question by reasoning and using tools.

You have access to these tools:
- Search: Look up information
- Calculate: Perform calculations

Use this format:
Thought: [your reasoning]
Action: [tool name]
Action Input: [input for tool]
Observation: [tool output]
... (repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Final Answer: [your answer]

Question: {question}

Begin!
Thought:"""
```

---

## 2. Prompt Composition and Reusability

### 2.1 Partial Prompts

Pre-fill some variables for reuse.

```python
from langchain.prompts import PromptTemplate

# Base template with multiple variables
base_prompt = PromptTemplate.from_template(
    """You are a {role} with expertise in {domain}.

Task: {task}

Context: {context}"""
)

# Create specialized versions
data_analyst_prompt = base_prompt.partial(
    role="data analyst",
    domain="statistical analysis"
)

# Now only need to provide task and context
result = data_analyst_prompt.format(
    task="Analyze sales trends",
    context="Q4 2023 data showed 15% growth"
)
```

### 2.2 Prompt Composition

Combine multiple prompts.

```python
from langchain.prompts import ChatPromptTemplate

# Reusable prompt pieces
system_prompt = ("system", "You are a {role}.")
task_prompt = ("human", "Task: {task}")
format_prompt = ("human", "Format your response as: {format}")

# Compose different combinations
basic_assistant = ChatPromptTemplate.from_messages([
    system_prompt,
    task_prompt
])

structured_assistant = ChatPromptTemplate.from_messages([
    system_prompt,
    task_prompt,
    format_prompt
])

# Use them
result1 = basic_assistant.format_messages(
    role="teacher",
    task="Explain photosynthesis"
)

result2 = structured_assistant.format_messages(
    role="teacher",
    task="Explain photosynthesis",
    format="bullet points"
)
```

### 2.3 Prompt Pipelines

Chain prompts for multi-step processing.

```python
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema import StrOutputParser

llm = ChatOpenAI(model="gpt-4")

# Step 1: Extract key points
extract_prompt = ChatPromptTemplate.from_template(
    "Extract 3 key points from: {text}"
)

# Step 2: Elaborate on each point
elaborate_prompt = ChatPromptTemplate.from_template(
    "Elaborate on these points in detail: {points}"
)

# Step 3: Summarize
summarize_prompt = ChatPromptTemplate.from_template(
    "Create a concise summary: {elaboration}"
)

# Create pipeline
extract_chain = extract_prompt | llm | StrOutputParser()
elaborate_chain = elaborate_prompt | llm | StrOutputParser()
summarize_chain = summarize_prompt | llm | StrOutputParser()

# Execute pipeline
text = "Long article about climate change..."
points = extract_chain.invoke({"text": text})
elaboration = elaborate_chain.invoke({"points": points})
summary = summarize_chain.invoke({"elaboration": elaboration})

print(summary)
```

---

## 3. Chain Types and Patterns

### 3.1 Sequential Chains

Execute steps in order, passing output to next step.

```python
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema import StrOutputParser

llm = ChatOpenAI(model="gpt-4")

# Define steps
step1 = (
    ChatPromptTemplate.from_template("Generate a {genre} story idea") 
    | llm 
    | StrOutputParser()
)

step2 = (
    ChatPromptTemplate.from_template("Write a short story based on: {idea}") 
    | llm 
    | StrOutputParser()
)

step3 = (
    ChatPromptTemplate.from_template("Create a title for: {story}") 
    | llm 
    | StrOutputParser()
)

# Execute sequentially
genre = "science fiction"
idea = step1.invoke({"genre": genre})
story = step2.invoke({"idea": idea})
title = step3.invoke({"story": story})

print(f"Title: {title}\n\nStory: {story}")
```

### 3.2 Parallel Chains

Execute multiple branches simultaneously.

```python
from langchain.schema.runnable import RunnableParallel

# Define parallel operations
parallel_chain = RunnableParallel(
    summary=(
        ChatPromptTemplate.from_template("Summarize: {text}") 
        | llm 
        | StrOutputParser()
    ),
    sentiment=(
        ChatPromptTemplate.from_template("Sentiment of: {text}") 
        | llm 
        | StrOutputParser()
    ),
    keywords=(
        ChatPromptTemplate.from_template("Extract keywords: {text}") 
        | llm 
        | StrOutputParser()
    ),
    word_count=(
        lambda x: {"word_count": len(x["text"].split())}
    )
)

# Execute all at once
text = "LangChain is an amazing framework for building LLM applications. It provides modular components and makes development faster."

results = parallel_chain.invoke({"text": text})

print(f"Summary: {results['summary']}")
print(f"Sentiment: {results['sentiment']}")
print(f"Keywords: {results['keywords']}")
print(f"Word count: {results['word_count']}")
```

### 3.3 Conditional Chains

Route based on intermediate results.

```python
from langchain.schema.runnable import RunnableBranch

# Define different processing paths
simple_response = (
    ChatPromptTemplate.from_template("Briefly answer: {question}") 
    | llm 
    | StrOutputParser()
)

detailed_response = (
    ChatPromptTemplate.from_template(
        "Provide a comprehensive answer with examples: {question}"
    ) 
    | llm 
    | StrOutputParser()
)

technical_response = (
    ChatPromptTemplate.from_template(
        "Provide a technical explanation with code examples: {question}"
    ) 
    | llm 
    | StrOutputParser()
)

# Routing function
def classify_question(inputs):
    """Classify question complexity"""
    question = inputs["question"].lower()
    if any(word in question for word in ["code", "implement", "algorithm"]):
        return "technical"
    elif any(word in question for word in ["explain", "how", "why"]):
        return "detailed"
    else:
        return "simple"

# Create branching logic
branch = RunnableBranch(
    (lambda x: classify_question(x) == "technical", technical_response),
    (lambda x: classify_question(x) == "detailed", detailed_response),
    simple_response  # default
)

# Test routing
questions = [
    "What is Python?",
    "Explain how neural networks work",
    "Implement a binary search algorithm"
]

for q in questions:
    result = branch.invoke({"question": q})
    print(f"Q: {q}")
    print(f"A: {result[:100]}...\n")
```

### 3.4 Map-Reduce Chains

Process items in parallel, then combine results.

```python
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema import StrOutputParser

llm = ChatOpenAI(model="gpt-4")

async def map_reduce_chain(documents: list[str]):
    """Summarize multiple documents"""
    
    # MAP: Summarize each document
    map_prompt = ChatPromptTemplate.from_template(
        "Summarize this document in 2-3 sentences:\n\n{doc}"
    )
    map_chain = map_prompt | llm | StrOutputParser()
    
    # Process all documents in parallel
    map_tasks = [
        map_chain.ainvoke({"doc": doc}) 
        for doc in documents
    ]
    summaries = await asyncio.gather(*map_tasks)
    
    # REDUCE: Combine summaries
    reduce_prompt = ChatPromptTemplate.from_template(
        """Combine these summaries into a cohesive overview:

{summaries}

Final summary:"""
    )
    reduce_chain = reduce_prompt | llm | StrOutputParser()
    
    combined_summaries = "\n\n".join(summaries)
    final_summary = await reduce_chain.ainvoke({"summaries": combined_summaries})
    
    return {
        "individual_summaries": summaries,
        "final_summary": final_summary
    }

# Usage
documents = [
    "Document 1 content...",
    "Document 2 content...",
    "Document 3 content..."
]

# result = asyncio.run(map_reduce_chain(documents))
```

---

## 4. Advanced LCEL Patterns

### 4.1 RunnablePassthrough

Pass input through while adding computed values.

```python
from langchain.schema.runnable import RunnablePassthrough

# Add computed fields to input
chain = (
    RunnablePassthrough.assign(
        word_count=lambda x: len(x["text"].split()),
        char_count=lambda x: len(x["text"]),
        uppercase=lambda x: x["text"].upper()
    )
)

result = chain.invoke({"text": "Hello world"})
print(result)
# Output: {
#     'text': 'Hello world',
#     'word_count': 2,
#     'char_count': 11,
#     'uppercase': 'HELLO WORLD'
# }
```

### 4.2 RunnableLambda

Wrap custom functions as Runnables.

```python
from langchain.schema.runnable import RunnableLambda

def custom_processor(input_dict):
    """Custom processing logic"""
    text = input_dict["text"]
    
    # Complex processing
    processed = text.strip().upper()
    words = processed.split()
    
    return {
        "original": text,
        "processed": processed,
        "word_list": words,
        "stats": {
            "words": len(words),
            "chars": len(processed)
        }
    }

# Wrap as Runnable
processor = RunnableLambda(custom_processor)

# Use in chain
chain = processor | (lambda x: f"Processed {x['stats']['words']} words")
result = chain.invoke({"text": "  hello world  "})
print(result)  # "Processed 2 words"
```

### 4.3 Dynamic Chain Construction

Build chains based on runtime conditions.

```python
def build_chain(task_type: str):
    """Build different chains based on task"""
    llm = ChatOpenAI(model="gpt-4")
    
    if task_type == "summarize":
        prompt = ChatPromptTemplate.from_template(
            "Summarize this text concisely:\n\n{text}"
        )
    elif task_type == "translate":
        prompt = ChatPromptTemplate.from_template(
            "Translate to {language}:\n\n{text}"
        )
    elif task_type == "analyze":
        prompt = ChatPromptTemplate.from_template(
            "Analyze the sentiment and key themes:\n\n{text}"
        )
    else:
        raise ValueError(f"Unknown task type: {task_type}")
    
    return prompt | llm | StrOutputParser()

# Use different chains
summarize_chain = build_chain("summarize")
translate_chain = build_chain("translate")

summary = summarize_chain.invoke({"text": "Long article..."})
translation = translate_chain.invoke({"text": "Hello", "language": "Spanish"})
```

### 4.4 Fallback Chains

Try primary chain, fall back if it fails.

```python
from langchain.schema.runnable import RunnableWithFallbacks

# Primary chain (might fail)
primary = ChatPromptTemplate.from_template("Complex task: {input}") | llm

# Fallback chain (simpler, more reliable)
fallback = ChatPromptTemplate.from_template("Simple task: {input}") | llm

# Chain with fallback
chain_with_fallback = primary.with_fallbacks([fallback])

result = chain_with_fallback.invoke({"input": "..."})
```

---

## 5. Error Handling and Debugging

### 5.1 Try-Except in Chains

```python
from langchain.schema.runnable import RunnableLambda

def safe_process(input_dict):
    """Process with error handling"""
    try:
        # Risky operation
        result = dangerous_function(input_dict["data"])
        return {"result": result, "status": "success"}
    except Exception as e:
        return {"result": None, "status": "error", "error": str(e)}

safe_processor = RunnableLambda(safe_process)

chain = safe_processor | (lambda x: x["result"] if x["status"] == "success" else "Error occurred")
```

### 5.2 Verbose Mode

See what's happening inside chains.

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4", verbose=True)  # Enable verbose

chain = prompt | llm | parser
result = chain.invoke({"input": "test"})

# Will print:
# > Entering new LLMChain chain...
# Prompt after formatting:
# [formatted prompt]
# > Finished chain.
```

### 5.3 Callbacks for Monitoring

```python
from langchain.callbacks import StdOutCallbackHandler
from langchain.callbacks.manager import CallbackManager

# Create callback handler
callback_manager = CallbackManager([StdOutCallbackHandler()])

llm = ChatOpenAI(
    model="gpt-4",
    callback_manager=callback_manager
)

chain = prompt | llm | parser
result = chain.invoke({"input": "test"})
# Will print detailed execution logs
```

### 5.4 Custom Callbacks

```python
from langchain.callbacks.base import BaseCallbackHandler

class CustomCallback(BaseCallbackHandler):
    """Custom monitoring callback"""
    
    def __init__(self):
        self.total_tokens = 0
        self.total_cost = 0
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        print(f"🔄 LLM Call Started with {len(prompts)} prompt(s)")
    
    def on_llm_end(self, response, **kwargs):
        tokens = response.llm_output.get("token_usage", {})
        prompt_tokens = tokens.get("prompt_tokens", 0)
        completion_tokens = tokens.get("completion_tokens", 0)
        
        self.total_tokens += prompt_tokens + completion_tokens
        
        # Calculate cost (GPT-4 pricing)
        cost = (prompt_tokens * 0.03 / 1000) + (completion_tokens * 0.06 / 1000)
        self.total_cost += cost
        
        print(f"✅ LLM Call Complete")
        print(f"   Tokens: {prompt_tokens + completion_tokens}")
        print(f"   Cost: ${cost:.4f}")
    
    def on_llm_error(self, error, **kwargs):
        print(f"❌ LLM Error: {error}")

# Use custom callback
callback = CustomCallback()
llm = ChatOpenAI(model="gpt-4", callbacks=[callback])

chain = prompt | llm | parser
result = chain.invoke({"input": "test"})

print(f"\nTotal Tokens: {callback.total_tokens}")
print(f"Total Cost: ${callback.total_cost:.4f}")
```

---

## 6. Production Chain Patterns

### 6.1 Caching Chain Results

```python
from functools import lru_cache
import hashlib
import json

class CachedChain:
    """Chain with result caching"""
    
    def __init__(self, chain):
        self.chain = chain
        self.cache = {}
    
    def _make_cache_key(self, input_dict):
        """Generate cache key from input"""
        input_str = json.dumps(input_dict, sort_keys=True)
        return hashlib.md5(input_str.encode()).hexdigest()
    
    def invoke(self, input_dict):
        """Invoke with caching"""
        cache_key = self._make_cache_key(input_dict)
        
        if cache_key in self.cache:
            print("✓ Cache hit")
            return self.cache[cache_key]
        
        print("→ Cache miss, calling LLM")
        result = self.chain.invoke(input_dict)
        self.cache[cache_key] = result
        
        return result

# Usage
base_chain = prompt | llm | parser
cached_chain = CachedChain(base_chain)

# First call: hits LLM
result1 = cached_chain.invoke({"text": "Hello"})

# Second call with same input: uses cache
result2 = cached_chain.invoke({"text": "Hello"})
```

### 6.2 Rate-Limited Chain

```python
import time
from collections import deque

class RateLimitedChain:
    """Chain with rate limiting"""
    
    def __init__(self, chain, max_calls_per_minute=10):
        self.chain = chain
        self.max_calls = max_calls_per_minute
        self.call_times = deque()
    
    def _wait_if_needed(self):
        """Wait if rate limit would be exceeded"""
        current_time = time.time()
        minute_ago = current_time - 60
        
        # Remove old call times
        while self.call_times and self.call_times[0] < minute_ago:
            self.call_times.popleft()
        
        # Check if we need to wait
        if len(self.call_times) >= self.max_calls:
            wait_time = 60 - (current_time - self.call_times[0])
            print(f"⏳ Rate limit reached, waiting {wait_time:.1f}s")
            time.sleep(wait_time + 0.1)
            self.call_times.popleft()
    
    def invoke(self, input_dict):
        """Invoke with rate limiting"""
        self._wait_if_needed()
        self.call_times.append(time.time())
        return self.chain.invoke(input_dict)

# Usage
base_chain = prompt | llm | parser
limited_chain = RateLimitedChain(base_chain, max_calls_per_minute=10)

# Will automatically rate limit
for i in range(15):
    result = limited_chain.invoke({"text": f"Message {i}"})
```

### 6.3 Retry Chain

```python
from tenacity import retry, stop_after_attempt, wait_exponential

class RetryChain:
    """Chain with automatic retries"""
    
    def __init__(self, chain, max_attempts=3):
        self.chain = chain
        self.max_attempts = max_attempts
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=1, max=10)
    )
    def invoke(self, input_dict):
        """Invoke with retries"""
        try:
            return self.chain.invoke(input_dict)
        except Exception as e:
            print(f"⚠️  Error occurred: {e}, retrying...")
            raise  # Re-raise to trigger retry

# Usage
base_chain = prompt | llm | parser
retry_chain = RetryChain(base_chain)

result = retry_chain.invoke({"text": "test"})
```

---

## 7. Real-World Example: Content Pipeline

```python
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema import StrOutputParser
from langchain.schema.runnable import RunnableParallel, RunnablePassthrough
import asyncio

class ContentPipeline:
    """Complete content generation and analysis pipeline"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0.7)
        self._build_chains()
    
    def _build_chains(self):
        """Build all chains"""
        
        # 1. Generate content
        self.generate_chain = (
            ChatPromptTemplate.from_template(
                "Write a {word_count} word article about {topic} in {style} style"
            )
            | self.llm
            | StrOutputParser()
        )
        
        # 2. Parallel analysis
        self.analyze_chain = RunnableParallel(
            readability=(
                ChatPromptTemplate.from_template(
                    "Rate the readability (1-10) of: {content}"
                )
                | self.llm
                | StrOutputParser()
            ),
            seo=(
                ChatPromptTemplate.from_template(
                    "Suggest 5 SEO keywords for: {content}"
                )
                | self.llm
                | StrOutputParser()
            ),
            summary=(
                ChatPromptTemplate.from_template(
                    "Create a meta description (150 chars) for: {content}"
                )
                | self.llm
                | StrOutputParser()
            )
        )
        
        # 3. Generate headline
        self.headline_chain = (
            ChatPromptTemplate.from_template(
                "Create 5 catchy headlines for this article:\n\n{content}"
            )
            | self.llm
            | StrOutputParser()
        )
    
    async def process(self, topic: str, word_count: int = 500, style: str = "professional"):
        """Run complete pipeline"""
        
        print(f"📝 Generating content about '{topic}'...")
        
        # Step 1: Generate content
        content = await self.generate_chain.ainvoke({
            "topic": topic,
            "word_count": word_count,
            "style": style
        })
        
        print(f"✓ Generated {len(content.split())} words\n")
        
        # Step 2: Parallel analysis and headline generation
        print("🔍 Analyzing content and generating headlines...")
        
        analysis, headlines = await asyncio.gather(
            self.analyze_chain.ainvoke({"content": content}),
            self.headline_chain.ainvoke({"content": content})
        )
        
        print("✓ Analysis complete\n")
        
        return {
            "content": content,
            "headlines": headlines,
            "readability_score": analysis["readability"],
            "seo_keywords": analysis["seo"],
            "meta_description": analysis["summary"]
        }

# Usage
async def main():
    pipeline = ContentPipeline()
    
    result = await pipeline.process(
        topic="Artificial Intelligence in Healthcare",
        word_count=500,
        style="accessible and engaging"
    )
    
    print("="*60)
    print("RESULTS")
    print("="*60)
    print("\nHEADLINES:")
    print(result["headlines"])
    print("\nMETA DESCRIPTION:")
    print(result["meta_description"])
    print("\nSEO KEYWORDS:")
    print(result["seo_keywords"])
    print("\nREADABILITY SCORE:")
    print(result["readability_score"])
    print("\nCONTENT:")
    print(result["content"][:200] + "...")

# asyncio.run(main())
```

---

## 📝 Practice Questions

### Conceptual Questions

1. What is the difference between few-shot and zero-shot prompting?
2. When should you use parallel chains vs sequential chains?
3. Explain the map-reduce pattern for document processing.
4. What are the benefits of using RunnablePassthrough?
5. How does chain-of-thought prompting improve reasoning?

### Coding Questions

1. Create a chain that generates content, translates it, and validates the translation.
2. Build a conditional chain that routes to different models based on question complexity.
3. Implement a custom callback that logs all prompts and responses to a file.
4. Create a map-reduce chain that summarizes a large dataset.
5. Build a self-consistency chain with voting mechanism.

---

## 🎯 Key Takeaways

- ✅ Good prompts have structure: role, task, constraints, format, examples
- ✅ Few-shot learning provides examples to guide model behavior
- ✅ Chain-of-thought prompting improves reasoning for complex problems
- ✅ Sequential chains process steps in order; parallel chains run simultaneously
- ✅ LCEL enables composable, readable chain construction
- ✅ Error handling and monitoring are essential for production
- ✅ Cache results, rate limit calls, and implement retries for robustness

---

## ➡️ Next Chapter

Ready to dive deep into Retrieval Augmented Generation (RAG)?

**[Continue to Chapter 6: Retrieval Augmented Generation →](./06_Retrieval_Augmented_Generation.md)**

---

*[← Previous Chapter](./04_LangChain_Core_Modules.md) | [Back to README](./README.md) | [Next Chapter →](./06_Retrieval_Augmented_Generation.md)*
