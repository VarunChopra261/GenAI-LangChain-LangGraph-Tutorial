# Chapter 2: LLM Concepts

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- How LLM parameters (temperature, top-p, top-k) affect outputs
- Context window management strategies
- The difference between chat models and completion models
- System messages, user messages, and assistant messages
- Streaming responses and why they matter
- Rate limits and how to handle them
- Cost optimization strategies
- When to use different model sizes and providers
- Fine-tuning vs prompt engineering vs RAG

---

## 1. LLM Parameters Deep Dive

### Temperature

**Temperature** controls the randomness of the model's output by scaling the probability distribution.

#### How It Works Mathematically

```
Without Temperature:
Next token probabilities: [0.7, 0.2, 0.08, 0.02]

With Temperature = 0.5 (lower, more focused):
Apply: prob_i = prob_i^(1/T)
Result: [0.84, 0.13, 0.02, 0.001]  ← More concentrated

With Temperature = 1.5 (higher, more random):
Apply: prob_i = prob_i^(1/T)
Result: [0.53, 0.27, 0.13, 0.07]   ← More spread out
```

#### Visual Explanation

```
Temperature = 0.0          Temperature = 0.7          Temperature = 1.5
(Deterministic)            (Balanced)                 (Creative)

     ████                      ███                       ██
     ████                      ███                       ██
"cat"████ 95%            "cat"███ 60%              "cat"██ 35%
     ████                      ██                        ██
     █                         ██ 25%              "dog" ██ 30%
"dog"█ 5%                "dog"██                         ██ 20%
                               █ 10%               "pet" ██
                         "pet" █                         █ 10%
                               █ 5%              "animal"█
                       "animal"█
                       
Always picks           Balanced choice            Explores alternatives
highest probability    with variety               frequently
```

#### Practical Code Example

```python
from openai import OpenAI

client = OpenAI()

prompt = "Complete this sentence: The future of AI is"

# Temperature = 0 (Deterministic)
response_det = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": prompt}],
    temperature=0,
    max_tokens=50
)
print("Temperature 0:", response_det.choices[0].message.content)
# Output (consistent): "The future of AI is promising, with rapid advancements..."

# Temperature = 0.7 (Balanced)
response_bal = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": prompt}],
    temperature=0.7,
    max_tokens=50
)
print("Temperature 0.7:", response_bal.choices[0].message.content)
# Output (varies): "The future of AI is exciting and full of potential..."

# Temperature = 1.5 (Creative)
response_cre = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": prompt}],
    temperature=1.5,
    max_tokens=50
)
print("Temperature 1.5:", response_cre.choices[0].message.content)
# Output (varied): "The future of AI is boundless, mysterious, transformative..."
```

#### When to Use Different Temperatures

| Temperature | Use Case | Examples |
|-------------|----------|----------|
| **0.0 - 0.2** | Deterministic, factual | Data extraction, code generation, math |
| **0.3 - 0.5** | Mostly consistent | Classification, Q&A, structured outputs |
| **0.6 - 0.8** | Balanced creativity | Chatbots, content writing, explanations |
| **0.9 - 1.2** | Creative variations | Brainstorming, storytelling, marketing |
| **1.3 - 2.0** | Highly experimental | Poetry, abstract ideas, exploration |

---

### Top-P (Nucleus Sampling)

**Top-P** (also called nucleus sampling) selects from the smallest set of tokens whose cumulative probability exceeds P.

#### How It Works

```
Token probabilities (sorted):
┌──────────┬──────┬──────────────┐
│  Token   │ Prob │ Cumulative   │
├──────────┼──────┼──────────────┤
│ "is"     │ 0.60 │ 0.60         │ ← Always included
│ "was" │ 0.20 │ 0.80         │
│ "seems"  │ 0.10 │ 0.90         │
│ "appears"│ 0.05 │ 0.95         │ ← top_p=0.9 stops here
│ "looks"  │ 0.03 │ 0.98         │ ← Excluded
│ "might"  │ 0.02 │ 1.00         │ ← Excluded
└──────────┴──────┴──────────────┘

With top_p = 0.9:
- Consider tokens: ["is", "was", "seems"]
- Ignore: ["appears", "looks", "might"]
- Renormalize probabilities and sample
```

#### Visual Comparison: Temperature vs Top-P

```
                 FULL DISTRIBUTION
                 
    60%  ████████████
    20%  ████
    10%  ██
     5%  █
     3%  ▌
     2%  ▌
     
Temperature:           Top-P:
Scales all probs      Cuts off unlikely tokens
    ↓                     ↓
Flattens or           Keeps top 90%
sharpens curve        (nucleus)
```

#### Code Example

```python
# Comparing temperature and top_p

# Option 1: Temperature only
response_temp = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Describe a sunset"}],
    temperature=0.7,
    max_tokens=50
)

# Option 2: Top-P only (recommended approach)
response_top_p = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Describe a sunset"}],
    top_p=0.9,
    temperature=1,  # Keep at 1 when using top_p
    max_tokens=50
)

# ⚠️ Don't use both simultaneously - pick one!
```

#### Best Practices

- ✅ Use **either** temperature **or** top_p, not both
- ✅ Top-P is generally more stable than high temperatures
- ✅ Default top_p=1.0 means no filtering (all tokens considered)
- ✅ top_p=0.9 is a good default for most creative tasks

---

### Top-K Sampling

**Top-K** limits selection to the K most likely tokens.

```python
# Top-K = 5: Only consider 5 most probable tokens

Token probabilities:
1. "is"     : 0.60  ✅ Included
2. "was"    : 0.20  ✅ Included
3. "seems"  : 0.10  ✅ Included
4. "appears": 0.05  ✅ Included
5. "looks"  : 0.03  ✅ Included
6. "might"  : 0.02  ❌ Excluded (beyond top-5)

Sample randomly from top 5, renormalized
```

**Note**: Top-K is less commonly used than temperature or top-p in modern LLMs. Many APIs don't expose it.

---

### Max Tokens

Controls the maximum length of the generated response.

```python
# Example: Limiting response length

prompt = "Write a comprehensive essay about artificial intelligence"

# Short response
response_short = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": prompt}],
    max_tokens=50  # ~37 words
)
# Output: "Artificial Intelligence (AI) represents one of the most 
# transformative technologies of our time. It encompasses machine learning,
# neural networks, and..."

# Medium response
response_medium = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": prompt}],
    max_tokens=200  # ~150 words
)

# Long response
response_long = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": prompt}],
    max_tokens=500  # ~375 words
)
```

#### Cost Implications

```
Input tokens:  10 tokens
Output tokens: 100 tokens

GPT-4 pricing (example):
- Input:  $0.03 / 1K tokens
- Output: $0.06 / 1K tokens

Cost = (10 × $0.03 / 1000) + (100 × $0.06 / 1000)
     = $0.0003 + $0.006
     = $0.0063 per request

1000 requests = $6.30
10,000 requests = $63.00
```

---

### Frequency and Presence Penalties

Control repetition in generated text.

#### Frequency Penalty

**Penalizes tokens based on how often they've appeared.**

```
Range: -2.0 to 2.0

frequency_penalty = 0.5

Token "the" appears 5 times in current output
Penalty = -0.5 × 5 = -2.5 (subtracted from logit)
→ Less likely to use "the" again
```

#### Presence Penalty

**Penalizes tokens that have appeared at all (binary).**

```
Range: -2.0 to 2.0

presence_penalty = 0.6

Token "cat" appeared once (yes/no = 1)
Penalty = -0.6 × 1 = -0.6
→ Encourages using "feline" or other synonyms
```

#### Code Example

```python
# Without penalties - may repeat words
response_no_penalty = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Describe a cat"}],
    max_tokens=100
)
# Output: "A cat is a small feline. Cats are popular pets. 
# Cats have fur. Cats are agile..."

# With penalties - more diverse vocabulary
response_with_penalty = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Describe a cat"}],
    max_tokens=100,
    frequency_penalty=0.7,  # Reduce repetition
    presence_penalty=0.5    # Encourage variety
)
# Output: "A cat is a small feline mammal, known for its 
# independence and agility. These creatures possess retractable claws..."
```

#### When to Use

| Penalty | Use Case |
|---------|----------|
| **Frequency 0.5-1.0** | Reduce word repetition in creative writing |
| **Presence 0.5-1.0** | Encourage diverse vocabulary |
| **Both together** | Maximum diversity in storytelling |
| **Neither (0)** | Factual content, code, structured data |

---

## 2. Context Windows

### Understanding Context Windows

The **context window** is the maximum number of tokens (input + output) the model can process in a single request.

```
┌────────────────────────────────────────────┐
│      CONTEXT WINDOW: 8,192 tokens         │
├────────────────────────────────────────────┤
│                                            │
│  System Message         (  50 tokens)     │
│  Conversation History   ( 3,000 tokens)   │
│  User's Current Query   (  150 tokens)    │
│  Retrieved Context/RAG  ( 2,000 tokens)   │
│  ─────────────────────────────────────    │
│  Total Input:            5,200 tokens     │
│                                            │
│  Available for Output:   2,992 tokens     │
│                                            │
└────────────────────────────────────────────┘
```

### Model Context Windows (2024-2026)

| Model | Context Window | Notes |
|-------|----------------|-------|
| **GPT-3.5-turbo** | 16K tokens | ~12K words |
| **GPT-4** | 8K tokens | Standard |
| **GPT-4-32K** | 32K tokens | ~24K words |
| **GPT-4-turbo** | 128K tokens | ~96K words |
| **Claude 3 Opus** | 200K tokens | ~150K words |
| **Claude 3 Sonnet** | 200K tokens | ~150K words |
| **Gemini 1.5 Pro** | 1M tokens | ~750K words |

### Context Window Management Strategies

#### Strategy 1: Sliding Window

Keep only recent messages.

```python
def manage_sliding_window(messages, max_tokens=4000):
    """Keep only the most recent messages that fit in window"""
    # Always keep system message
    system_msg = messages[0] if messages[0]["role"] == "system" else None
    recent_messages = []
    token_count = 0
    
    # Start from most recent, work backwards
    for msg in reversed(messages[1:] if system_msg else messages):
        msg_tokens = len(encoding.encode(msg["content"]))
        if token_count + msg_tokens > max_tokens:
            break
        recent_messages.insert(0, msg)
        token_count += msg_tokens
    
    # Add system message back
    if system_msg:
        recent_messages.insert(0, system_msg)
    
    return recent_messages

# Usage
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Hi there"},
    {"role": "assistant", "content": "Hello! How can I help?"},
    # ... many more messages ...
    {"role": "user", "content": "What did we discuss earlier?"}
]

trimmed_messages = manage_sliding_window(messages, max_tokens=4000)
```

#### Strategy 2: Summarization

Summarize old conversations.

```python
def summarize_conversation(messages):
    """Summarize old messages to save tokens"""
    # Take messages beyond a threshold
    old_messages = messages[1:-10]  # Skip system and keep last 10
    
    # Create summary prompt
    conversation_text = "\n".join([
        f"{msg['role']}: {msg['content']}" 
        for msg in old_messages
    ])
    
    summary_prompt = f"""Summarize this conversation concisely:

{conversation_text}

Summary:"""
    
    summary = client.chat.completions.create(
        model="gpt-3.5-turbo",  # Cheaper model for summaries
        messages=[{"role": "user", "content": summary_prompt}],
        max_tokens=200
    )
    
    # Replace old messages with summary
    return [
        messages[0],  # System message
        {"role": "system", "content": f"Previous conversation summary: {summary.choices[0].message.content}"},
        *messages[-10:]  # Recent messages
    ]
```

#### Strategy 3: Semantic Compression

Keep only semantically important messages.

```python
def compress_semantically(messages, importance_threshold=0.7):
    """Keep only important messages based on embeddings"""
    from sklearn.metrics.pairwise import cosine_similarity
    
    # Get embedding of current query
    query = messages[-1]["content"]
    query_embedding = get_embedding(query)
    
    # Calculate importance of each message
    important_messages = [messages[0]]  # Always keep system
    
    for msg in messages[1:-1]:  # Skip system and current query
        msg_embedding = get_embedding(msg["content"])
        similarity = cosine_similarity(
            [query_embedding], 
            [msg_embedding]
        )[0][0]
        
        if similarity > importance_threshold:
            important_messages.append(msg)
    
    important_messages.append(messages[-1])  # Add current query
    return important_messages
```

#### Strategy 4: Chunking for Long Documents

```python
def chunk_document(text, chunk_size=1000, overlap=100):
    """Split long document into overlapping chunks"""
    import tiktoken
    
    encoding = tiktoken.encoding_for_model("gpt-4")
    tokens = encoding.encode(text)
    chunks = []
    
    for i in range(0, len(tokens), chunk_size - overlap):
        chunk_tokens = tokens[i:i + chunk_size]
        chunk_text = encoding.decode(chunk_tokens)
        chunks.append(chunk_text)
    
    return chunks

# Process each chunk
document = "very long document..."
chunks = chunk_document(document, chunk_size=2000)

results = []
for i, chunk in enumerate(chunks):
    print(f"Processing chunk {i+1}/{len(chunks)}")
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "user", "content": f"Summarize this text:\n\n{chunk}"}
        ]
    )
    results.append(response.choices[0].message.content)

# Combine results
final_summary = "\n".join(results)
```

---

## 3. Chat Models vs Completion Models

### Completion Models (Legacy)

**Input**: Raw text string  
**Output**: Continuation of that text

```python
# Old-style completion (being phased out)
prompt = "Once upon a time"
# Model continues: "there was a princess who lived in a castle..."
```

### Chat Models (Modern)

**Input**: List of messages with roles  
**Output**: Assistant's response

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "4"},
    {"role": "user", "content": "And 4+4?"}
]
# Model responds: "8"
```

### Message Roles Explained

#### System Message

**Purpose**: Set the assistant's behavior, personality, and constraints.

```python
{"role": "system", "content": "You are a expert Python programmer who writes clean, well-documented code."}
```

**Characteristics:**
- Usually the first message
- Persistent throughout conversation
- Strong influence on behavior
- Not visible to end users

**Examples:**

```python
# Helpful assistant
{"role": "system", "content": "You are a helpful, respectful, and honest assistant."}

# Domain expert
{"role": "system", "content": "You are a medical expert specializing in cardiology. Provide accurate, evidence-based information."}

# Character roleplay
{"role": "system", "content": "You are Sherlock Holmes. Respond with deductive reasoning and Victorian-era speech."}

# Output formatting
{"role": "system", "content": "Always respond in JSON format with keys: analysis,sentiment, confidence."}
```

#### User Message

**Purpose**: The human's input/query.

```python
{"role": "user", "content": "How do I implement a binary search tree in Python?"}
```

#### Assistant Message

**Purpose**: The AI's responses (used for conversation history).

```python
{"role": "assistant", "content": "I'll help you implement a binary search tree. Here's a basic implementation..."}
```

### Complete Chat Example

```python
from openai import OpenAI

client = OpenAI()

# Multi-turn conversation
messages = [
    {
        "role": "system",
        "content": "You are a Python tutor. Explain concepts clearly with examples."
    },
    {
        "role": "user",
        "content": "What is a list comprehension?"
    },
    {
        "role": "assistant",
        "content": "A list comprehension is a concise way to create lists in Python. For example: [x**2 for x in range(5)] creates [0, 1, 4, 9, 16]."
    },
    {
        "role": "user",
        "content": "Can you add a condition to it?"
    }
]

response = client.chat.completions.create(
    model="gpt-4",
    messages=messages
)

print(response.choices[0].message.content)
# Output: "Yes! You can add an if condition: [x**2 for x in range(10) if x % 2 == 0] 
# creates [0, 4, 16, 36, 64] - only squares of even numbers."
```

---

## 4. Streaming Responses

### Why Streaming Matters

**Without Streaming:**
```
User sends request → Wait 5-10 seconds → Entire response arrives
└─ Poor UX, feels slow
```

**With Streaming:**
```
User sends request → Tokens arrive incrementally → Response builds in real-time
└─ Better UX, feels responsive
```

### Implementing Streaming

```python
from openai import OpenAI

client = OpenAI()

# Enable streaming
response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Explain quantum computing"}],
    stream=True  # ← Enable streaming
)

# Process chunks as they arrive
print("Response: ", end="")
for chunk in response:
    if chunk.choices[0].delta.content:
        content = chunk.choices[0].delta.content
        print(content, end="", flush=True)
print()  # New line at end
```

### Advanced Streaming with Status

```python
import sys

def stream_response(prompt):
    """Stream response with visual indicator"""
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )
    
    print("🤖 Assistant: ", end="", flush=True)
    full_response = ""
    
    for chunk in response:
        # Check if there's content in this chunk
        if chunk.choices[0].delta.content:
            content = chunk.choices[0].delta.content
            print(content, end="", flush=True)
            full_response += content
        
        # Check if stream is done
        if chunk.choices[0].finish_reason == "stop":
            print("\n✓ Complete")
            break
    
    return full_response

# Usage
result = stream_response("Write a haiku about coding")
```

### Streaming in Web Applications

```python
from flask import Flask, Response, stream_with_context

app = Flask(__name__)

@app.route('/chat', methods=['POST'])
def chat():
    prompt = request.json['prompt']
    
    def generate():
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            stream=True
        )
        
        for chunk in response:
            if chunk.choices[0].delta.content:
                # Yield Server-Sent Events format
                yield f"data: {chunk.choices[0].delta.content}\n\n"
    
    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream'
    )
```

---

## 5. Rate Limits and Error Handling

### Understanding Rate Limits

LLM APIs have multiple rate limits:

```
┌─────────────────────────────────────────┐
│          RATE LIMIT TYPES               │
├─────────────────────────────────────────┤
│                                         │
│  1. Requests Per Minute (RPM)          │
│     • GPT-4: 200-500 RPM (tier based)  │
│                                         │
│  2. Tokens Per Minute (TPM)            │
│     • GPT-4: 40K-300K TPM              │
│                                         │
│  3. Concurrent Requests                 │
│     • Usually 10-100 simultaneous      │
│                                         │
└─────────────────────────────────────────┘
```

### Rate Limit Errors

```python
try:
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}]
    )
except openai.RateLimitError as e:
    print(f"Rate limit exceeded: {e}")
    # Error: "Rate limit reached for gpt-4 in organization org-XXX 
    #         on requests per min (RPM): Limit 200, Used 200, Requested 1"
```

### Robust Error Handling

```python
import openai
import time
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)

@retry(
    retry=retry_if_exception_type((
        openai.RateLimitError,
        openai.APITimeoutError,
        openai.APIConnectionError
    )),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    stop=stop_after_attempt(5)
)
def call_llm_with_retry(messages, **kwargs):
    """Call LLM with automatic retry logic"""
    try:
        response = client.chat.completions.create(
            messages=messages,
            **kwargs
        )
        return response.choices[0].message.content
        
    except openai.RateLimitError as e:
        print(f"⚠️  Rate limit hit, retrying... ({e})")
        raise  # Trigger retry
        
    except openai.APITimeoutError as e:
        print(f"⚠️  Request timeout, retrying... ({e})")
        raise
        
    except openai.APIConnectionError as e:
        print(f"⚠️  Connection error, retrying... ({e})")
        raise
        
    except openai.AuthenticationError as e:
        print(f"❌ Authentication failed: {e}")
        return None  # Don't retry auth errors
        
    except openai.BadRequestError as e:
        print(f"❌ Bad request: {e}")
        return None  # Don't retry bad requests
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return None

# Usage
result = call_llm_with_retry(
    messages=[{"role": "user", "content": "Hello"}],
    model="gpt-4",
    temperature=0.7
)
```

### Token-Based Rate Limiting

```python
import asyncio
from collections import deque
from time import time

class RateLimiter:
    """Token bucket rate limiter for API calls"""
    
    def __init__(self, rpm=200, tpm=40000):
        self.rpm = rpm  # Requests per minute
        self.tpm = tpm  # Tokens per minute
        self.request_times = deque()
        self.token_usage = deque()
    
    def _clean_old_entries(self):
        """Remove entries older than 1 minute"""
        current_time = time()
        minute_ago = current_time - 60
        
        # Clean request times
        while self.request_times and self.request_times[0] < minute_ago:
            self.request_times.popleft()
        
        # Clean token usage
        while self.token_usage and self.token_usage[0][0] < minute_ago:
            self.token_usage.popleft()
    
    async def acquire(self, estimated_tokens=1000):
        """Wait until rate limit allows this request"""
        while True:
            self._clean_old_entries()
            
            # Check request limit
            if len(self.request_times) >= self.rpm:
                wait_time = 60 - (time() - self.request_times[0])
                print(f"RPM limit reached, waiting {wait_time:.1f}s")
                await asyncio.sleep(wait_time + 0.1)
                continue
            
            # Check token limit
            current_tokens = sum(tokens for _, tokens in self.token_usage)
            if current_tokens + estimated_tokens > self.tpm:
                wait_time = 60 - (time() - self.token_usage[0][0])
                print(f"TPM limit reached, waiting {wait_time:.1f}s")
                await asyncio.sleep(wait_time + 0.1)
                continue
            
            # Add this request
            current_time = time()
            self.request_times.append(current_time)
            self.token_usage.append((current_time, estimated_tokens))
            break
    
# Usage
limiter = RateLimiter(rpm=200, tpm=40000)

async def make_rate_limited_call(prompt):
    await limiter.acquire(estimated_tokens=1000)
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# Make multiple calls
async def main():
    tasks = [make_rate_limited_call(f"Question {i}") for i in range(300)]
    results = await asyncio.gather(*tasks)
    return results

# asyncio.run(main())
```

---

## 6. Cost Optimization Strategies

### Understanding LLM Costs

```
COST FACTORS:
1. Input tokens (cheaper)
2. Output tokens (more expensive)
3. Model size (larger = more expensive)
4. Volume (bulk discounts may apply)

Example (GPT-4):
Input:  $0.03 per 1K tokens
Output: $0.06 per 1K tokens
```

### Strategy 1: Use Appropriate Models

```python
def choose_model(task_complexity):
    """Select cheapest model that can handle the task"""
    if task_complexity == "simple":
        return "gpt-3.5-turbo"  # 10x cheaper
    elif task_complexity == "medium":
        return "gpt-4"
    else:  # complex
        return "gpt-4-turbo"

# Example usage
tasks = [
    ("Extract email from text", "simple"),
    ("Write a creative story", "medium"),
    ("Complex code refactoring", "complex")
]

for task, complexity in tasks:
    model = choose_model(complexity)
    print(f"{task} → {model}")
```

### Strategy 2: Prompt Optimization

**Bad (expensive):**
```python
prompt = """
You are a helpful assistant. Please read the following document carefully 
and provide a comprehensive analysis of its contents. Make sure to include 
all relevant details and provide thorough explanations for each point.

[10,000 word document]

Based on the above document, what is the main theme?
"""
# Cost: ~15,000 input tokens × $0.03 / 1K = $0.45 per call
```

**Good (optimized):**
```python
prompt = """
Identify the main theme:

[10,000 word document]

Main theme:
"""
# Cost: ~10,500 input tokens × $0.03 / 1K = $0.315 per call (30% saving)
```

### Strategy 3: Caching

```python
import hashlib
import json
from functools import lru_cache
import pickle

class LLMCache:
    """Persistent cache for LLM responses"""
    
    def __init__(self, cache_file="llm_cache.pkl"):
        self.cache_file = cache_file
        try:
            with open(cache_file, 'rb') as f:
                self.cache = pickle.load(f)
        except FileNotFoundError:
            self.cache = {}
    
    def _make_key(self, messages, model, temperature):
        """Create cache key from request parameters"""
        # Only cache deterministic calls (temperature=0)
        if temperature != 0:
            return None
        
        key_data = {
            "messages": messages,
            "model": model
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get(self, messages, model, temperature):
        """Get cached response if available"""
        key = self._make_key(messages, model, temperature)
        if key is None:
            return None
        return self.cache.get(key)
    
    def set(self, messages, model, temperature, response):
        """Cache response"""
        key = self._make_key(messages, model, temperature)
        if key is None:
            return
        self.cache[key] = response
        
        # Persist to disk
        with open(self.cache_file, 'wb') as f:
            pickle.dump(self.cache, f)
    
    def clear(self):
        """Clear cache"""
        self.cache = {}
        if os.path.exists(self.cache_file):
            os.remove(self.cache_file)

# Usage
cache = LLMCache()

def cached_llm_call(messages, model="gpt-4", temperature=0):
    """Call LLM with caching"""
    # Check cache
    cached = cache.get(messages, model, temperature)
    if cached:
        print("✓ Cache hit")
        return cached
    
    # Make actual call
    print("→ API call")
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature
    )
    
    result = response.choices[0].message.content
    
    # Store in cache
    cache.set(messages, model, temperature, result)
    return result

# First call: API call
result1 = cached_llm_call([{"role": "user", "content": "What is 2+2?"}])
# Second call with same input: Cache hit (free!)
result2 = cached_llm_call([{"role": "user", "content": "What is 2+2?"}])
```

### Strategy 4: Batch Processing

```python
async def batch_process(prompts, batch_size=10):
    """Process multiple prompts efficiently"""
    import asyncio
    
    async def process_one(prompt):
        # Add small delay to respect rate limits
        await asyncio.sleep(0.1)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",  # Cheaper model for batch
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    
    # Process in batches
    results = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        batch_results = await asyncio.gather(*[process_one(p) for p in batch])
        results.extend(batch_results)
        print(f"Processed batch {i//batch_size + 1}")
    
    return results

# Usage
prompts = [f"Summarize topic {i}" for i in range(100)]
# results = asyncio.run(batch_process(prompts))
```

### Strategy 5: Token Usage Monitoring

```python
class CostTracker:
    """Track LLM API costs"""
    
    def __init__(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_requests = 0
        
        # Pricing (update as needed)
        self.pricing = {
            "gpt-4": {"input": 0.03 / 1000, "output": 0.06 / 1000},
            "gpt-3.5-turbo": {"input": 0.0015 / 1000, "output": 0.002 / 1000}
        }
    
    def track_usage(self, response, model):
        """Track token usage from response"""
        usage = response.usage
        self.total_input_tokens += usage.prompt_tokens
        self.total_output_tokens += usage.completion_tokens
        self.total_requests += 1
        
        # Calculate cost for this request
        input_cost = usage.prompt_tokens * self.pricing[model]["input"]
        output_cost = usage.completion_tokens * self.pricing[model]["output"]
        total_cost = input_cost + output_cost
        
        print(f"Request cost: ${total_cost:.4f}")
        return total_cost
    
    def get_total_cost(self, model):
        """Calculate total cost so far"""
        input_cost = self.total_input_tokens * self.pricing[model]["input"]
        output_cost = self.total_output_tokens * self.pricing[model]["output"]
        return input_cost + output_cost
    
    def report(self, model):
        """Print cost report"""
        total_cost = self.get_total_cost(model)
        print(f"\n{'='*50}")
        print(f"COST REPORT")
        print(f"{'='*50}")
        print(f"Total Requests:    {self.total_requests}")
        print(f"Input Tokens:      {self.total_input_tokens:,}")
        print(f"Output Tokens:     {self.total_output_tokens:,}")
        print(f"Total Cost:        ${total_cost:.2f}")
        print(f"Avg Cost/Request:  ${total_cost/self.total_requests:.4f}")
        print(f"{'='*50}\n")

# Usage
tracker = CostTracker()

response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Hello"}]
)

tracker.track_usage(response, "gpt-4")
tracker.report("gpt-4")
```

---

## 7. Model Selection Guide

### When to Use Each Model

| Model | Best For | Avoid For |
|-------|----------|-----------|
| **GPT-3.5-turbo** | Simple tasks, high volume, cost-sensitive | Complex reasoning, code generation |
| **GPT-4** | Complex reasoning, accuracy critical | High-volume simple tasks (expensive) |
| **GPT-4-turbo** | Long contexts, latest knowledge | Budget constraints |
| **Claude 3 Opus** | Long documents, nuanced writing | Cost-sensitive applications |
| **Claude 3 Sonnet** | Balanced performance/cost | Highest accuracy requirements |
| **Claude 3 Haiku** | Speed and cost optimization | Complex reasoning |

### Decision Tree

```
Start: What's your primary concern?
│
├─ COST
│  ├─ Simple task? → GPT-3.5-turbo
│  └─ Complex task? → Claude Sonnet
│
├─ ACCURACY
│  ├─ Moderate? → GPT-4
│  └─ Critical? → Claude Opus or GPT-4-turbo
│
├─ SPEED
│  └─ → Claude Haiku or GPT-3.5-turbo
│
└─ CONTEXT LENGTH
   ├─ < 8K tokens? → GPT-4
   ├─ < 100K tokens? → GPT-4-turbo or Claude
   └─ > 100K tokens? → Claude 3 or Gemini
```

---

## 8. Production Best Practices

### ✅ Checklist for Production

```python
class ProductionLLMClient:
    """Production-ready LLM client with best practices"""
    
    def __init__(self):
        self.client = OpenAI()
        self.cache = LLMCache()
        self.tracker = CostTracker()
        self.rate_limiter = RateLimiter()
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=1, max=10)
    )
    async def call(
        self,
        messages: list,
        model: str = "gpt-4",
        temperature: float = 0.7,
        max_tokens: int = 1000,
        use_cache: bool = True
    ):
        """
        Production-ready LLM call with:
        - Caching
        - Rate limiting
        - Error handling
        - Cost tracking
        - Logging
        """
        # Check cache (only for deterministic calls)
        if use_cache and temperature == 0:
            cached = self.cache.get(messages, model, temperature)
            if cached:
                logger.info("Cache hit")
                return cached
        
        # Rate limiting
        await self.rate_limiter.acquire(estimated_tokens=max_tokens)
        
        # Make API call
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            # Track usage
            self.tracker.track_usage(response, model)
            
            # Extract result
            result = response.choices[0].message.content
            
            # Cache if applicable
            if use_cache and temperature == 0:
                self.cache.set(messages, model, temperature, result)
            
            # Log success
            logger.info(f"Successful LLM call: {model}")
            
            return result
            
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise
```

---

## 📝 Practice Questions

### Conceptual Questions

1. When should you use temperature vs top-p for controlling randomness?
2. Explain why output tokens are typically more expensive than input tokens.
3. What happens when a conversation exceeds the context window?
4. Why is temperature=0 still not 100% deterministic?
5. When would you choose GPT-3.5 over GPT-4?

### Coding Questions

1. Implement a sliding window to keep conversations within 4000 tokens.
2. Create a cost estimator that predicts the cost before making an API call.
3. Build a caching system that evicts old entries after 1 hour.
4. Write a function to automatically choose the cheapest model for a task.
5. Implement a rate limiter that handles both RPM and TPM limits.

### System Design Questions

1. Design a system to process 1 million documents with LLMs cost-effectively.
2. How would you implement a conversation system with unlimited history?
3. Design a fallback strategy when primary LLM provider is down.

### Debugging Questions

1. Your LLM responses are getting cut off. What could be wrong?
2. Costs are 10x higher than expected. How do you debug?
3. Some requests fail with rate limits, others succeed. Why?

---

## 🎯 Key Takeaways

- ✅ Use either temperature OR top-p, not both
- ✅ Context windows are limited; implement management strategies
- ✅ Always handle rate limits with retries and backoff
- ✅ Cache deterministic calls (temperature=0) to save costs
- ✅ Choose the smallest model that can do the job
- ✅ Track token usage and costs in production
- ✅ Use streaming for better user experience
- ✅ Implement proper error handling for all API calls

---

## 📚 Further Reading

- [OpenAI API Documentation](https://platform.openai.com/docs)
- [Token Counting Best Practices](https://github.com/openai/openai-cookbook)
- [Rate Limit Guide](https://platform.openai.com/docs/guides/rate-limits)

---

## ➡️ Next Chapter

Ready to dive into LangChain and see how it simplifies LLM development?

**[Continue to Chapter 3: LangChain Introduction →](./03_LangChain_Introduction.md)**

---

*[← Previous Chapter](./01_GenAI_Foundations.md) | [Back to README](./README.md) | [Next Chapter →](./03_LangChain_Introduction.md)*
