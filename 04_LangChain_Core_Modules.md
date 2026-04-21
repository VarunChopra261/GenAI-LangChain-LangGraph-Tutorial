# Chapter 4: LangChain Core Modules

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- LangChain's Model I/O module: LLMs, Chat Models, Prompts, Output Parsers
- The Retrieval module: Document Loaders, Text Splitters, Embeddings, Vector Stores
- The Memory module: Conversation state management
- The Agent module: Tools and autonomous decision-making
- How these modules work together
- Best practices for each module

---

## 1. Model I/O Module

The **Model I/O** module handles all interactions with language models.

```
┌────────────────────────────────────────┐
│         MODEL I/O PIPELINE             │
├────────────────────────────────────────┤
│                                        │
│  Input → Prompt → LLM → Output Parser │
│                                        │
│  1. Format input with prompt template │
│  2. Send to language model            │
│  3. Parse model's output              │
│                                        │
└────────────────────────────────────────┘
```

### 1.1 Language Models

LangChain supports two types of models:

#### LLMs (Legacy Completion Models)

```python
from langchain.llms import OpenAI

# Legacy text completion
llm = OpenAI(model="gpt-3.5-turbo-instruct", temperature=0.7)
response = llm.invoke("Tell me a joke")
print(response)
```

**Note**: Text completion models are being phased out. Use Chat Models instead.

#### Chat Models (Modern)

```python
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage, AIMessage

# Modern chat interface
chat = ChatOpenAI(model="gpt-4", temperature=0.7)

messages = [
    SystemMessage(content="You are a helpful assistant"),
    HumanMessage(content="What is Python?")
]

response = chat.invoke(messages)
print(response.content)
```

#### Multiple Providers

```python
# OpenAI
from langchain_openai import ChatOpenAI
openai_chat = ChatOpenAI(model="gpt-4")

# Anthropic Claude
from langchain_anthropic import ChatAnthropic
claude_chat = ChatAnthropic(model="claude-3-opus-20240229")

# Google
from langchain_google_genai import ChatGoogleGenerativeAI
gemini_chat = ChatGoogleGenerativeAI(model="gemini-pro")

# HuggingFace
from langchain_community.chat_models import ChatHuggingFace
hf_chat = ChatHuggingFace(model="meta-llama/Llama-2-7b-chat-hf")

# Same interface for all!
response = openai_chat.invoke([HumanMessage(content="Hello")])
```

### 1.2 Prompt Templates

Prompt templates help you create reusable, parameterized prompts.

#### Simple String Templates

```python
from langchain.prompts import PromptTemplate

# Basic template
template = "Tell me a {adjective} joke about {topic}"
prompt = PromptTemplate.from_template(template)

# Use it
formatted = prompt.format(adjective="funny", topic="programming")
print(formatted)
# Output: "Tell me a funny joke about programming"

# Or in a chain
chain = prompt | llm
result = chain.invoke({"adjective": "funny", "topic": "AI"})
```

#### Chat Prompt Templates

```python
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

# Chat-style template
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}"),
    ("human", "{user_input}")
])

messages = chat_prompt.format_messages(
    role="helpful AI assistant",
    user_input="What is machine learning?"
)

response = chat.invoke(messages)
```

#### Few-Shot Prompts

```python
from langchain.prompts import FewShotPromptTemplate

# Define examples
examples = [
    {"input": "happy", "output": "sad"},
    {"input": "tall", "output": "short"},
    {"input": "hot", "output": "cold"}
]

# Example template
example_template = """
Input: {input}
Output: {output}
"""

example_prompt = PromptTemplate(
    input_variables=["input", "output"],
    template=example_template
)

# Few-shot template
few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="Give the antonym of the word:",
    suffix="Input: {input}\nOutput:",
    input_variables=["input"]
)

formatted = few_shot_prompt.format(input="big")
print(formatted)
# Output:
# Give the antonym of the word:
#
# Input: happy
# Output: sad
#
# Input: tall
# Output: short
#
# Input: hot
# Output: cold
#
# Input: big
# Output:
```

### 1.3 Output Parsers

Output parsers structure LLM responses into usable formats.

#### String Parser

```python
from langchain.schema import StrOutputParser

parser = StrOutputParser()

chain = prompt | llm | parser
result = chain.invoke({"topic": "AI"})
# result is a plain string, not AIMessage object
```

#### Structured Output Parser

```python
from langchain.output_parsers import StructuredOutputParser, ResponseSchema

# Define expected structure
response_schemas = [
    ResponseSchema(name="answer", description="Answer to the question"),
    ResponseSchema(name="confidence", description="Confidence score 0-100"),
    ResponseSchema(name="source", description="Where this info came from")
]

parser = StructuredOutputParser.from_response_schemas(response_schemas)

# Get format instructions
format_instructions = parser.get_format_instructions()

# Create prompt with instructions
prompt = ChatPromptTemplate.from_template(
    """Answer the question as best you can.
    
{format_instructions}

Question: {question}"""
)

# Chain it
chain = prompt | llm | parser

result = chain.invoke({
    "question": "What is the capital of France?",
    "format_instructions": format_instructions
})

print(result)
# Output: {
#     'answer': 'Paris',
#     'confidence': '100',
#     'source': 'General knowledge'
# }
```

#### Pydantic Parser

```python
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

# Define data model
class PersonInfo(BaseModel):
    name: str = Field(description="Person's full name")
    age: int = Field(description="Person's age in years")
    occupation: str = Field(description="Person's job")
    hobbies: list[str] = Field(description="List of hobbies")

parser = PydanticOutputParser(pydantic_object=PersonInfo)

prompt = ChatPromptTemplate.from_template(
    """Extract information about the person from the text.

{format_instructions}

Text: {text}"""
)

chain = prompt | llm | parser

text = "John Smith is a 35-year-old software engineer who enjoys hiking, reading, and photography."
result = chain.invoke({
    "text": text,
    "format_instructions": parser.get_format_instructions()
})

print(result)
# Output: PersonInfo object with typed fields
print(f"Name: {result.name}")
print(f"Age: {result.age}")
print(f"Hobbies: {result.hobbies}")
```

#### JSON Parser

```python
from langchain.output_parsers import SimpleJsonOutputParser

parser = SimpleJsonOutputParser()

prompt = ChatPromptTemplate.from_template(
    """Return a JSON object with information about {topic}.
Include: name, description, category, and 3 key facts as a list."""
)

chain = prompt | llm | parser

result = chain.invoke({"topic": "Python programming"})
print(result)
# Output: {
#     "name": "Python",
#     "description": "High-level programming language",
#     "category": "Programming Language",
#     "key_facts": ["Created by Guido van Rossum", "First released in 1991", "Known for readability"]
# }
```

---

## 2. Retrieval Module

The **Retrieval** module handles loading, processing, and searching external data.

```
┌──────────────────────────────────────────────┐
│         RETRIEVAL PIPELINE                    │
├──────────────────────────────────────────────┤
│                                              │
│  Documents → Loader → Splitter → Embeddings │
│                                ↓             │
│                         Vector Store         │
│                                ↓             │
│                          Retriever           │
│                                              │
└──────────────────────────────────────────────┘
```

### 2.1 Document Loaders

Load data from various sources.

#### Text Files

```python
from langchain.document_loaders import TextLoader

loader = TextLoader("document.txt")
documents = loader.load()

print(f"Loaded {len(documents)} document(s)")
print(f"Content preview: {documents[0].page_content[:200]}")
print(f"Metadata: {documents[0].metadata}")
```

#### PDFs

```python
from langchain.document_loaders import PyPDFLoader

loader = PyPDFLoader("research_paper.pdf")
documents = loader.load()

# Each page is a separate document
for i, doc in enumerate(documents):
    print(f"Page {i+1}: {len(doc.page_content)} characters")
```

#### Web Pages

```python
from langchain.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://example.com")
documents = loader.load()

print(f"Loaded {len(documents[0].page_content)} characters from webpage")
```

#### Directory of Files

```python
from langchain.document_loaders import DirectoryLoader

# Load all .txt files from a directory
loader = DirectoryLoader(
    "documents/",
    glob="**/*.txt",
    loader_cls=TextLoader
)
documents = loader.load()

print(f"Loaded {len(documents)} documents from directory")
```

#### CSV Files

```python
from langchain.document_loaders import CSVLoader

loader = CSVLoader("data.csv")
documents = loader.load()

# Each row becomes a document
print(f"Loaded {len(documents)} rows")
```

### 2.2 Text Splitters

Split large documents into smaller chunks for processing.

#### Character Splitter

```python
from langchain.text_splitter import CharacterTextSplitter

text = "..." # Long text

splitter = CharacterTextSplitter(
    chunk_size=1000,      # Max characters per chunk
    chunk_overlap=200,    # Overlap between chunks
    separator="\n\n"      # Split on paragraphs
)

chunks = splitter.split_text(text)
print(f"Split into {len(chunks)} chunks")
```

#### Recursive Character Splitter (Recommended)

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]  # Try these in order
)

chunks = splitter.split_text(text)
```

#### Token-Based Splitter

```python
from langchain.text_splitter import TokenTextSplitter

splitter = TokenTextSplitter(
    chunk_size=500,      # Max tokens per chunk
    chunk_overlap=50
)

chunks = splitter.split_text(text)
```

#### Splitting Documents (Not Just Text)

```python
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load documents
loader = TextLoader("large_document.txt")
documents = loader.load()

# Split documents (preserves metadata)
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
split_docs = splitter.split_documents(documents)

for doc in split_docs[:3]:
    print(f"Chunk: {doc.page_content[:100]}...")
    print(f"Metadata: {doc.metadata}\n")
```

### 2.3 Embeddings

Convert text to vectors for semantic search.

#### OpenAI Embeddings

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

# Embed a single text
text = "LangChain is a framework for LLM applications"
vector = embeddings.embed_query(text)

print(f"Vector dimension: {len(vector)}")  # 1536
print(f"First 5 values: {vector[:5]}")
```

#### Embedding Multiple Documents

```python
texts = [
    "Python is a programming language",
    "Machine learning is a subset of AI",
    "LangChain simplifies LLM development"
]

vectors = embeddings.embed_documents(texts)
print(f"Embedded {len(vectors)} documents")
print(f"Each vector has {len(vectors[0])} dimensions")
```

#### Other Embedding Providers

```python
# HuggingFace
from langchain_community.embeddings import HuggingFaceEmbeddings
hf_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Cohere
from langchain_community.embeddings import CohereEmbeddings
cohere_embeddings = CohereEmbeddings(model="embed-english-v3.0")
```

### 2.4 Vector Stores

Store and search embeddings efficiently.

#### Chroma (Local, Simple)

```python
from langchain.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()

# Create from texts
texts = ["Document 1 content", "Document 2 content", "Document 3 content"]
vectorstore = Chroma.from_texts(texts, embeddings)

# Or from documents
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

loader = TextLoader("document.txt")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000)
chunks = splitter.split_documents(documents)

vectorstore = Chroma.from_documents(chunks, embeddings)

# Search
results = vectorstore.similarity_search("query", k=3)
for doc in results:
    print(doc.page_content)
```

#### FAISS (High Performance)

```python
from langchain.vectorstores import FAISS

vectorstore = FAISS.from_documents(chunks, embeddings)

# Save to disk
vectorstore.save_local("vectorstore_data")

# Load from disk
loaded_vectorstore = FAISS.load_local(
    "vectorstore_data",
    embeddings,
    allow_dangerous_deserialization=True
)

# Search
results = loaded_vectorstore.similarity_search("query", k=3)
```

#### Pinecone (Cloud, Production)

```python
from langchain.vectorstores import Pinecone as LangChainPinecone
import pinecone

# Initialize Pinecone
pinecone.init(api_key="your-api-key", environment="us-west1-gcp")

# Create index
index_name = "langchain-demo"
pinecone.create_index(
    name=index_name,
    dimension=1536,
    metric="cosine"
)

# Create vector store
vectorstore = LangChainPinecone.from_documents(
    chunks,
    embeddings,
    index_name=index_name
)

# Search
results = vectorstore.similarity_search("query", k=3)
```

### 2.5 Retrievers

Retrievers provide a standard interface for searching.

#### Basic Retriever

```python
# Convert vector store to retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}  # Return top 3 results
)

# Use retriever
docs = retriever.invoke("What is LangChain?")
for doc in docs:
    print(doc.page_content)
```

#### MMR (Maximum Marginal Relevance)

Returns diverse results, not just similar ones.

```python
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.5}
)

docs = retriever.invoke("machine learning")
```

#### Similarity Score Threshold

Only return results above a confidence threshold.

```python
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.8, "k": 5}
)

docs = retriever.invoke("query")
```

---

## 3. Memory Module

The **Memory** module maintains conversation state across interactions.

### 3.1 Conversation Buffer Memory

Stores all conversation history.

```python
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()

# Save interactions
memory.save_context(
    {"input": "Hi, my name is Alice"},
    {"output": "Hello Alice! Nice to meet you."}
)

memory.save_context(
    {"input": "What's the weather like?"},
    {"output": "I don't have access to weather data."}
)

# Load history
history = memory.load_memory_variables({})
print(history)
# Output: {
#     'history': 'Human: Hi, my name is Alice\nAI: Hello Alice!...'
# }
```

### 3.2 Conversation Buffer Window Memory

Keeps only the last N interactions.

```python
from langchain.memory import ConversationBufferWindowMemory

# Keep last 3 interactions
memory = ConversationBufferWindowMemory(k=3)

# As conversation grows, old messages are dropped
for i in range(10):
    memory.save_context(
        {"input": f"Message {i}"},
        {"output": f"Response {i}"}
    )

history = memory.load_memory_variables({})
print(history)  # Only last 3 interactions
```

### 3.3 Conversation Summary Memory

Summarizes old conversations to save tokens.

```python
from langchain.memory import ConversationSummaryMemory
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4")
memory = ConversationSummaryMemory(llm=llm)

# Save conversations
memory.save_context(
    {"input": "Tell me about Python"},
    {"output": "Python is a high-level programming language..."}
)

memory.save_context(
    {"input": "What about Java?"},
    {"output": "Java is an object-oriented language..."}
)

# Get summary instead of full history
history = memory.load_memory_variables({})
print(history['history'])
# Output: "The human asked about Python and Java. The AI explained both are programming languages..."
```

### 3.4 Using Memory in Chains

```python
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4")
memory = ConversationBufferMemory()

conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True  # See what's happening
)

# First interaction
response1 = conversation.invoke({"input": "Hi, I'm working on a Python project"})
print(response1['response'])

# Second interaction - memory is used
response2 = conversation.invoke({"input": "What language was I using again?"})
print(response2['response'])
# Output: "You mentioned you're working on a Python project."
```

---

## 4. Agent Module

The **Agent** module gives LLMs tools and autonomy.

### 4.1 Tools

Tools are functions LLMs can call.

```python
from langchain.tools import Tool

def search_wikipedia(query: str) -> str:
    """Search Wikipedia for information"""
    # Simplified - would actually call Wikipedia API
    return f"Wikipedia results for: {query}"

def calculator(expression: str) -> str:
    """Evaluate mathematical expressions"""
    try:
        result = eval(expression)
        return str(result)
    except:
        return "Error in calculation"

tools = [
    Tool(
        name="Wikipedia",
        func=search_wikipedia,
        description="Useful for looking up factual information"
    ),
    Tool(
        name="Calculator",
        func=calculator,
        description="Useful for mathematical calculations. Input should be a valid Python expression."
    )
]
```

### 4.2 Creating an Agent

```python
from langchain.agents import create_react_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

llm = ChatOpenAI(model="gpt-4", temperature=0)

# ReAct prompt template
template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

prompt = PromptTemplate.from_template(template)

# Create agent
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)

# Use agent
result = agent_executor.invoke({
    "input": "What is the population of France times 2?"
})
print(result['output'])
```

### 4.3 Agent Flow

```
Question: "What is the population of France times 2?"

┌─────────────────────────────────────────┐
│ 1. Thought: I need to find population  │
│    Action: Wikipedia                    │
│    Action Input: "France population"    │
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│ 2. Observation: "France has 67 million"│
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│ 3. Thought: Now I need to multiply     │
│    Action: Calculator                   │
│    Action Input: "67000000 * 2"        │
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│ 4. Observation: "134000000"            │
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│ 5. Thought: I now know the answer      │
│    Final Answer: "134 million"          │
└─────────────────────────────────────────┘
```

---

## 5. Putting It All Together: Complete RAG System

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain.memory import ConversationBufferMemory

class RAGSystem:
    """Complete RAG system using all core modules"""
    
    def __init__(self, document_path: str):
        # 1. Model I/O setup
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)
        self.embeddings = OpenAIEmbeddings()
        
        # 2. Retrieval setup
        self._setup_retrieval(document_path)
        
        # 3. Memory setup
        self.memory = ConversationBufferMemory(
            return_messages=True,
            memory_key="chat_history"
        )
        
        # 4. Create RAG chain
        self._create_chain()
    
    def _setup_retrieval(self, document_path: str):
        """Load, split, and store documents"""
        # Load
        loader = TextLoader(document_path)
        documents = loader.load()
        
        # Split
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = splitter.split_documents(documents)
        
        # Store
        vectorstore = Chroma.from_documents(
            chunks,
            self.embeddings
        )
        self.retriever = vectorstore.as_retriever(k=3)
    
    def _create_chain(self):
        """Create RAG chain with memory"""
        template = """Answer the question based on the context and chat history.

Context: {context}

Chat History: {chat_history}

Question: {question}

Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        self.chain = (
            {
                "context": self.retriever,
                "chat_history": lambda x: self.memory.load_memory_variables({})["chat_history"],
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
    
    def ask(self, question: str) -> str:
        """Ask a question and get an answer"""
        answer = self.chain.invoke(question)
        
        # Save to memory
        self.memory.save_context(
            {"input": question},
            {"output": answer}
        )
        
        return answer

# Usage
rag = RAGSystem("company_docs.txt")

print(rag.ask("What is our vacation policy?"))
print(rag.ask("Can you summarize what you just told me?"))  # Uses memory
```

---

## 📝 Practice Questions

### Conceptual Questions

1. What are the four core modules in LangChain?
2. Explain the difference between Document Loaders and Text Splitters.
3. Why use Output Parsers instead of plain text responses?
4. What is the difference between Buffer Memory and Summary Memory?
5. How do agents decide which tools to use?

### Coding Questions

1. Create a custom output parser that extracts key-value pairs from text.
2. Build a document loader that loads from multiple file types.
3. Implement a custom text splitter that splits on custom markers.
4. Create a memory system that stores conversations in a database.
5. Build a tool that searches your local file system.

---

## 🎯 Key Takeaways

- ✅ Model I/O: Prompts, LLMs, and Output Parsers work together
- ✅ Retrieval: Load, split, embed, store, and search documents
- ✅ Memory: Maintain conversation context across interactions
- ✅ Agents: Give LLMs tools and reasoning capabilities
- ✅ All modules use the Runnable interface
- ✅ Modules compose together to build complex systems

---

**[Continue to Chapter 5: Prompts and Chains →](./05_Prompts_and_Chains.md)**

---

*[← Previous Chapter](./03_LangChain_Introduction.md) | [Back to README](./README.md) | [Next Chapter →](./05_Prompts_and_Chains.md)*
