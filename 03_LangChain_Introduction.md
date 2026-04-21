# Chapter 3: LangChain Introduction

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- What LangChain is and why it exists
- The problems LangChain solves
- LangChain's architecture and design philosophy
- The Runnable interface and LCEL (LangChain Expression Language)
- Key abstractions:Model I/O, Retrieval, Agents
- How to set up LangChain
- Your first LangChain program
- When to use LangChain vs raw API calls

---

## 1. What is LangChain?

### The Problem LangChain Solves

**Before LangChain:**

```python
# Lots of boilerplate code
import openai

# Setup
openai.api_key = "sk-..."

# Simple chat requires multiple lines
messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "What is Python?"}
]

response = openai.ChatCompletion.create(
    model="gpt-4",
    messages=messages,
    temperature=0.7
)

answer = response.choices[0].message.content

# Want to add memory? Write custom code
# Want to chain operations? More custom code
# Want to add tools? Even more code
# Want RAG? Implement everything yourself
```

**With LangChain:**

```python
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage

# Setup
llm = ChatOpenAI(model="gpt-4", temperature=0.7)

# Simple chat
answer = llm.invoke([HumanMessage(content="What is Python?")])

# Want memory? Use built-in classes
# Want to chain? Use LCEL operators
# Want tools? Use LangChain's tool framework
# Want RAG? Use LangChain's retrieval module
```

### What Is LangChain?

**LangChain** is a framework for developing applications powered by language models.

**Key Features:**

1. **Modular Components**: Pre-built, composable pieces
2. **Chains**: Link operations together
3. **Agents**: Give LLMs tools and autonomy
4. **Memory**: Persistent conversation state
5. **Retrieval**: Document loading and vector search
6. **Callbacks**: Hooks for logging and monitoring

**Think of LangChain as:**
```
LangChain : LLM Applications
    :: Express.js : Web Applications
    :: React : UIs
```

It's a framework that provides structure and best practices.

---

## 2. LangChain Philosophy and Architecture

### Design Principles

```
┌─────────────────────────────────────────┐
│     LANGCHAIN DESIGN PRINCIPLES         │
├─────────────────────────────────────────┤
│                                         │
│  1. MODULARITY                          │
│     → Components work independently     │
│     → Mix and match as needed           │
│                                         │
│  2. COMPOSABILITY                       │
│     → Combine simple pieces             │
│     → Build complex systems             │
│                                         │
│  3. STANDARDIZATION                     │
│     → Common interfaces (Runnable)      │
│     → Easy to swap implementations      │
│                                         │
│  4. PRODUCTION-READY                    │
│     → Error handling                    │
│     → Async support                     │
│     → Streaming                         │
│                                         │
└─────────────────────────────────────────┘
```

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   LANGCHAIN STACK                        │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                    YOUR APPLICATION                      │
│   (Chatbot, RAG System, Agent, etc.)                    │
└─────────────────────────────────────────────────────────┘
                           ↕
┌─────────────────────────────────────────────────────────┐
│                   LANGCHAIN MODULES                      │
├──────────────┬──────────────┬─────────────┬────────────┤
│  Model I/O   │  Retrieval   │   Memory    │   Agents   │
│              │              │             │            │
│ • Prompts    │ • Loaders    │ • Buffer    │ • Tools    │
│ • LLMs       │ • Splitters  │ • Summary   │ • Executor │
│ • Parsers    │ • Embeddings │ • Entity    │ • ReAct    │
└──────────────┴──────────────┴─────────────┴────────────┘
                           ↕
┌─────────────────────────────────────────────────────────┐
│                  RUNNABLE INTERFACE                      │
│        (invoke, stream, batch, async methods)           │
└─────────────────────────────────────────────────────────┘
                           ↕
┌─────────────────────────────────────────────────────────┐
│                   LLM PROVIDERS                          │
│    OpenAI, Anthropic, Cohere, HuggingFace, etc.        │
└─────────────────────────────────────────────────────────┘
```

### Core Concepts

#### 1. Components

Self-contained, reusable pieces:
- **LLMs**: Language model interfaces
- **Prompts**: Template management
- **Document Loaders**: Load from various sources
- **Vector Stores**: Store and search embeddings
- **Tools**: Functions LLMs can call

#### 2. Chains

Sequences of operations:
```python
# Chain: Prompt → LLM → Parser
chain = prompt_template | llm | output_parser
result = chain.invoke({"topic": "AI"})
```

#### 3. Agents

LLMs with tools and decision-making:
```python
# Agent decides which tools to use
agent = create_agent(llm, tools=[search, calculator])
result = agent.invoke("What's 25% of the GDP of France?")
# Agent: Uses search → calculator → formulates answer
```

---

## 3. The Runnable Interface

### What Is Runnable?

**Runnable** is LangChain's standard interface. Almost everything in LangChain is a Runnable.

**Key Methods:**

```python
class Runnable:
    def invoke(self, input):
        """Run synchronously with single input"""
        pass
    
    def batch(self, inputs):
        """Run with multiple inputs"""
        pass
    
    def stream(self, input):
        """Stream output as it's generated"""
        pass
    
    async def ainvoke(self, input):
        """Async version of invoke"""
        pass
    
    async def abatch(self, inputs):
        """Async version of batch"""
        pass
    
    async def astream(self, input):
        """Async version of stream"""
        pass
```

### Why Runnable Matters

**Consistency:**
```python
# All these use the same interface
llm.invoke(input)
chain.invoke(input)
agent.invoke(input)
retriever.invoke(input)

# Easy to swap implementations
component = llm  # or chain, or agent
result = component.invoke(input)  # Works for all!
```

**Composability:**
```python
# Chain Runnables with | operator
chain = runnable1 | runnable2 | runnable3
# Equivalent to: runnable3(runnable2(runnable1(input)))
```

### Runnable Examples

```python
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage

llm = ChatOpenAI(model="gpt-4")

# 1. Invoke (single input)
response = llm.invoke([HumanMessage(content="Hello")])
print(response.content)
# Output: "Hello! How can I assist you today?"

# 2. Batch (multiple inputs)
responses = llm.batch([
    [HumanMessage(content="What is 2+2?")],
    [HumanMessage(content="What is 3+3?")],
    [HumanMessage(content="What is 4+4?")]
])
for resp in responses:
    print(resp.content)
# Output:
# "2+2 equals 4."
# "3+3 equals 6."
# "4+4 equals 8."

# 3. Stream (incremental output)
for chunk in llm.stream([HumanMessage(content="Count to 10")]):
    print(chunk.content, end="", flush=True)
# Output: "1, 2, 3, 4, 5, 6, 7, 8, 9, 10"

# 4. Async invoke
import asyncio

async def async_example():
    response = await llm.ainvoke([HumanMessage(content="Hi")])
    print(response.content)

# asyncio.run(async_example())
```

---

## 4. LCEL: LangChain Expression Language

### What Is LCEL?

**LCEL** is a declarative way to compose chains using the `|` (pipe) operator.

```python
# LCEL syntax
chain = component1 | component2 | component3

# Equivalent to:
def chain(input):
    result1 = component1(input)
    result2 = component2(result1)
    result3 = component3(result2)
    return result3
```

### Why LCEL?

**Benefits:**

1. **Declarative**: Describe what, not how
2. **Readable**: Clear data flow
3. **Automatic Streaming**: Get streaming for free
4. **Automatic Async**: Async support built-in
5. **Automatic Batching**: Batch operations automatically
6. **Logging**: Built-in observability

### LCEL Examples

#### Example 1: Simple Chain

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

# Define components
prompt = ChatPromptTemplate.from_template(
    "Tell me a joke about {topic}"
)
llm = ChatOpenAI(model="gpt-4")

# Create chain with LCEL
chain = prompt | llm

# Run chain
result = chain.invoke({"topic": "programming"})
print(result.content)
# Output: "Why do programmers prefer dark mode? 
#          Because light attracts bugs!"
```

**What Happened:**
```
1. Input: {"topic": "programming"}
2. Prompt formats: "Tell me a joke about programming"
3. LLM generates response
4. Output: AIMessage with joke
```

#### Example 2: Chain with Output Parser

```python
from langchain.schema import StrOutputParser

# Parse output to string
chain = prompt | llm | StrOutputParser()

result = chain.invoke({"topic": "Python"})
print(result)  # Direct string, not AIMessage
print(type(result))  # <class 'str'>
```

#### Example 3: Multi-Step Chain

```python
from langchain.prompts import ChatPromptTemplate

# Step 1: Generate topic ideas
idea_prompt = ChatPromptTemplate.from_template(
    "Suggest 3 {category} topics. Return as comma-separated list."
)

# Step 2: Pick one and write about it
write_prompt = ChatPromptTemplate.from_template(
    "Write a short paragraph about: {topic}"
)

# Create multi-step chain
idea_chain = idea_prompt | llm | StrOutputParser()
write_chain = write_prompt | llm | StrOutputParser()

# Execute
topics = idea_chain.invoke({"category": "technology"})
print(f"Topics: {topics}")

# Pick first topic
first_topic = topics.split(",")[0].strip()
paragraph = write_chain.invoke({"topic": first_topic})
print(f"\nParagraph:\n{paragraph}")
```

#### Example 4: Parallel Chains

```python
from langchain.schema.runnable import RunnableParallel

# Create multiple chains
sentiment_chain = (
    ChatPromptTemplate.from_template("Sentiment of: {text}") 
    | llm 
    | StrOutputParser()
)

summary_chain = (
    ChatPromptTemplate.from_template("Summarize: {text}") 
    | llm 
    | StrOutputParser()
)

keywords_chain = (
    ChatPromptTemplate.from_template("Keywords from: {text}") 
    | llm 
    | StrOutputParser()
)

# Run in parallel
parallel_chain = RunnableParallel(
    sentiment=sentiment_chain,
    summary=summary_chain,
    keywords=keywords_chain
)

text = "LangChain is an amazing framework for building LLM applications."
results = parallel_chain.invoke({"text": text})

print(f"Sentiment: {results['sentiment']}")
print(f"Summary: {results['summary']}")
print(f"Keywords: {results['keywords']}")
```

### LCEL with Passthrough

```python
from langchain.schema.runnable import RunnablePassthrough

# Pass input through while adding LLM output
chain = (
    RunnablePassthrough.assign(
        llm_response=(
            ChatPromptTemplate.from_template("Respond to: {input}") 
            | llm 
            | StrOutputParser()
        )
    )
)

result = chain.invoke({"input": "Hello"})
print(result)
# Output: {
#   'input': 'Hello',
#   'llm_response': 'Hello! How can I assist you today?'
# }
```

---

## 5. Installation and Setup

### Install LangChain

```bash
# Core LangChain
pip install langchain

# OpenAI integration
pip install langchain-openai

# Community integrations (optional)
pip install langchain-community

# Additional dependencies
pip install python-dotenv
```

### Environment Setup

Create `.env` file:

```bash
OPENAI_API_KEY=sk-your-api-key-here
LANGCHAIN_TRACING_V2=true  # Optional: Enable LangSmith tracing
LANGCHAIN_API_KEY=your-langsmith-key  # Optional
```

### Basic Configuration

```python
# config.py
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Verify OpenAI API key
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found in environment")

print("✓ Configuration loaded successfully")
```

---

## 6. Your First LangChain Program

### Hello World

```python
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4",
    temperature=0.7
)

# Create messages
messages = [
    SystemMessage(content="You are a helpful assistant"),
    HumanMessage(content="What is LangChain?")
]

# Get response
response = llm.invoke(messages)
print(response.content)
```

### Simple Q&A Chain

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser

# 1. Define prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant."),
    ("human", "{question}")
])

# 2. Initialize LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

# 3. Create chain
chain = prompt | llm | StrOutputParser()

# 4. Run chain
questions = [
    "What is Python?",
    "What is machine learning?",
    "What is LangChain?"
]

for q in questions:
    answer = chain.invoke({"question": q})
    print(f"Q: {q}")
    print(f"A: {answer}\n")
```

### Translation Chain

```python
# Translation system
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema import StrOutputParser

# Create translation prompt
translation_prompt = ChatPromptTemplate.from_messages([
    ("system", "Translate the following text to {target_language}"),
    ("human", "{text}")
])

# Create chain
translator = translation_prompt | ChatOpenAI() | StrOutputParser()

# Translate
english_text = "Hello, how are you?"
spanish = translator.invoke({
    "text": english_text,
    "target_language": "Spanish"
})
french = translator.invoke({
    "text": english_text,
    "target_language": "French"
})

print(f"English: {english_text}")
print(f"Spanish: {spanish}")
print(f"French: {french}")
```

### Sequential Chain

```python
# Multi-step processing
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.schema import StrOutputParser

llm = ChatOpenAI(model="gpt-4")

# Step 1: Generate story idea
idea_prompt = ChatPromptTemplate.from_template(
    "Generate a creative story idea about {theme}"
)
idea_chain = idea_prompt | llm | StrOutputParser()

# Step 2: Write the story
story_prompt = ChatPromptTemplate.from_template(
    "Write a short story based on this idea: {idea}"
)
story_chain = story_prompt | llm | StrOutputParser()

# Step 3: Create a title
title_prompt = ChatPromptTemplate.from_template(
    "Create a catchy title for this story: {story}"
)
title_chain = title_prompt | llm | StrOutputParser()

# Execute pipeline
theme = "time travel"
idea = idea_chain.invoke({"theme": theme})
print(f"Idea: {idea}\n")

story = story_chain.invoke({"idea": idea})
print(f"Story: {story}\n")

title = title_chain.invoke({"story": story})
print(f"Title: {title}")
```

---

## 7. LangChain vs Raw API Calls

### When to Use LangChain

✅ **Use LangChain when:**

- Building complex multi-step workflows
- Need agent capabilities (tool calling, reasoning)
- Want RAG (retrieval-augmented generation)
- Need conversation memory
- Require multiple LLM providers
- Building production applications
- Want observability and logging
- Need pre-built components

### When to Use Raw APIs

✅ **Use Raw APIs when:**

- Single, simple LLM call
- Maximum control required
- Minimal dependencies preferred
- Learning LLM basics
- Integration with specific LLM features not in LangChain

### Comparison Example

#### Raw API Approach

```python
import openai

# Lots of manual setup
openai.api_key = "sk-..."

def chat_with_memory(messages_history, new_message):
    """Manual memory management"""
    messages_history.append({
        "role": "user",
        "content": new_message
    })
    
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=messages_history
    )
    
    assistant_message = response.choices[0].message.content
    messages_history.append({
        "role": "assistant",
        "content": assistant_message
    })
    
    return assistant_message

# Usage
history = [{"role": "system", "content": "You are helpful"}]
response1 = chat_with_memory(history, "Hi")
response2 = chat_with_memory(history, "What's my name?")
# Need to manually persist history, handle errors, etc.
```

#### LangChain Approach

```python
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

# Automatic memory management
llm = ChatOpenAI(model="gpt-4")
memory = ConversationBufferMemory()
conversation = ConversationChain(
    llm=llm,
    memory=memory
)

# Usage (memory handled automatically)
response1 = conversation.invoke({"input": "Hi, I'm Alice"})
response2 = conversation.invoke({"input": "What's my name?"})
print(response2)
# Output: "Your name is Alice."
```

---

## 8. Key LangChain Modules Overview

We'll dive deep into these in later chapters, but here's a preview:

### Model I/O

**Purpose**: Interact with language models

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser

# Components
llm = ChatOpenAI()  # Model
prompt = ChatPromptTemplate.from_template("...")  # Prompt
parser = StrOutputParser()  # Output parser

# Chain them
chain = prompt | llm | parser
```

### Retrieval

**Purpose**: Load and search external data

```python
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma

# Load documents
loader = TextLoader("document.txt")
documents = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000)
chunks = splitter.split_documents(documents)

# Create vector store
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)

# Search
results = vectorstore.similarity_search("query", k=3)
```

### Memory

**Purpose**: Maintain conversation state

```python
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()
memory.save_context(
    {"input": "Hi, I'm Alice"},
    {"output": "Hello Alice! Nice to meet you."}
)
memory.load_memory_variables({})
# {'history': 'Human: Hi, I\'m Alice\nAI: Hello Alice! Nice to meet you.'}
```

### Agents

**Purpose**: Give LLMs tools and decision-making

```python
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool

# Define tools
def calculator(expression: str) -> str:
    return str(eval(expression))

tools = [
    Tool(name="Calculator", func=calculator, description="Performs math")
]

# Create agent
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools)

# Use agent
result = agent_executor.invoke({"input": "What is 25 * 4?"})
```

---

## 9. Common Mistakes and Best Practices

### ❌ Mistake 1: Not Using LCEL

**Bad:**
```python
# Verbose, manual composition
prompt_result = prompt.format(input="Hello")
llm_result = llm.invoke(prompt_result)
final_result = parser.parse(llm_result)
```

**Good:**
```python
# Clean, compositional
chain = prompt | llm | parser
result = chain.invoke({"input": "Hello"})
```

### ❌ Mistake 2: Ignoring Async

**Bad:**
```python
# Slow: Sequential processing
results = []
for input in inputs:
    result = chain.invoke(input)  # Waits for each
    results.append(result)
```

**Good:**
```python
# Fast: Parallel processing
results = await chain.abatch(inputs)  # All at once
```

### ❌ Mistake 3: Not Using Streaming

**Bad:**
```python
# User waits for complete response
response = llm.invoke(long_prompt)
print(response)  # Shows all at once after delay
```

**Good:**
```python
# Incremental display
for chunk in llm.stream(long_prompt):
    print(chunk.content, end="", flush=True)
```

### ✅ Best Practice: Use Type Hints

```python
from typing import Dict, List

def process_input(data: Dict[str, str]) -> List[str]:
    """Clear types improve maintainability"""
    chain = prompt | llm | parser
    result = chain.invoke(data)
    return result
```

### ✅ Best Practice: Error Handling

```python
from langchain.schema import AIMessage

try:
    result = chain.invoke({"input": user_input})
except Exception as e:
    print(f"Error: {e}")
    result = AIMessage(content="Sorry, an error occurred.")
```

---

## 10. Real-World Example: Document Q&A

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough

# 1. Load and process document
loader = TextLoader("company_handbook.txt")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
chunks = splitter.split_documents(documents)

# 2. Create vector store
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3. Create RAG chain
template = """Answer the question based on the following context:

Context: {context}

Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(template)
llm = ChatOpenAI(model="gpt-4")

# Build RAG chain with LCEL
rag_chain = (
    {
        "context": retriever,  # Automatically retrieves relevant chunks
        "question": RunnablePassthrough()  # Passes question through
    }
    | prompt
    | llm
    | StrOutputParser()
)

# 4. Ask questions
questions = [
    "What is the vacation policy?",
    "How do I submit expenses?",
    "What are the working hours?"
]

for q in questions:
    answer = rag_chain.invoke(q)
    print(f"Q: {q}")
    print(f"A: {answer}\n")
```

---

## 📝 Practice Questions

### Conceptual Questions

1. What problems does LangChain solve compared to using raw LLM APIs?
2. Explain the Runnable interface and why it's important.
3. What is LCEL and how does it improve code readability?
4. When would you use LangChain vs calling OpenAI API directly?
5. What are the four main modules in LangChain?

### Coding Questions

1. Create a chain that translates English to Spanish, then Spanish to French.
2. Build a chain that generates a joke, then explains why it's funny.
3. Implement a custom Runnable class with invoke, batch, and stream methods.
4. Create a parallel chain that analyzes text for sentiment, entities, and keywords.
5. Build a simple RAG system for a collection of documents.

### System Design Questions

1. Design a customer support system using LangChain components.
2. How would you implement conversation memory for 1000+ concurrent users?
3. Design a document processing pipeline using LangChain.

---

## 🎯 Key Takeaways

- ✅ LangChain provides modular, composable components for LLM apps
- ✅ The Runnable interface standardizes all components
- ✅ LCEL (|operator) enables declarative chain composition
- ✅ Four key modules: Model I/O, Retrieval, Memory, Agents
- ✅ Use LangChain for complex apps, raw APIs for simple calls
- ✅ Chains automatically support sync, async, streaming, and batching
- ✅ Start simple, compose complexity incrementally

---

## 📚 Further Reading

- [LangChain Documentation](https://python.langchain.com/)
- [LCEL Guide](https://python.langchain.com/docs/expression_language/)
- [Runnable Interface](https://python.langchain.com/docs/expression_language/interface)

---

## ➡️ Next Chapter

Ready to explore LangChain's core modules in depth?

**[Continue to Chapter 4: LangChain Core Modules →](./04_LangChain_Core_Modules.md)**

---

*[← Previous Chapter](./02_LLM_Concepts.md) | [Back to README](./README.md) | [Next Chapter →](./04_LangChain_Core_Modules.md)*
