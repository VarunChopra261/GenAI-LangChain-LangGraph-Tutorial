# Chapter 12: Memory and State Management

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- Advanced memory patterns in LangChain/LangGraph
- State persistence strategies
- Database-backed memory systems
- Vector memory for semantic search
- Entity memory tracking
- Conversation summarization
- Memory optimization techniques
- Production memory patterns

---

## 1. Memory Types Overview

```
CONVERSATION BUFFER MEMORY
└→ Stores: All messages
└→ Pros: Complete history
└→ Cons: Grows indefinitely
└→ Use: Short conversations

CONVERSATION WINDOW MEMORY
└→ Stores: Last N messages
└→ Pros: Fixed size
└→ Cons: Loses old context
└→ Use: Long conversations, limited context

CONVERSATION SUMMARY MEMORY
└→ Stores: Summarized history
└→ Pros: Compact, scalable
└→ Cons: Loses details
└→ Use: Very long conversations

ENTITY MEMORY
└→ Stores: Facts about entities
└→ Pros: Tracks specific info
└→ Cons: Complex to manage
└→ Use: Customer data, profiles

VECTOR MEMORY
└→ Stores: Semantically indexed memories
└→ Pros: Relevance-based retrieval
└→ Cons: Requires embeddings
└→ Use: Large knowledge bases
```

---

## 2. Conversation Buffer Memory

```python
from langchain.memory import Conversationbuffer memoryBufferMemory
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain

# Basic buffer memory
memory = ConversationBufferMemory(
    memory_key="history",
    return_messages=True
)

# Use in chain
llm = ChatOpenAI(model="gpt-4", temperature=0)
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

# Multi-turn conversation
response1 = conversation.predict(input="Hi, I'm Alice")
print(response1)

response2 = conversation.predict(input="What's my name?")
print(response2)  # "Your name is Alice"

# View memory
print(memory.load_memory_variables({}))
# {'history': [
#     HumanMessage(content="Hi, I'm Alice"),
#     AIMessage(content="Hello Alice!"),
#     HumanMessage(content="What's my name?"),
#     AIMessage(content="Your name is Alice")
# ]}
```

### Custom Buffer Memory

```python
class CustomBufferMemory:
    """Custom implementation of buffer memory"""
    
    def __init__(self, max_messages: int = None):
        self.messages = []
        self.max_messages = max_messages
    
    def add_message(self, role: str, content: str):
        """Add message to history"""
        self.messages.append({"role": role, "content": content})
        
        # Trim if exceeds max
        if self.max_messages and len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
    
    def get_messages(self):
        """Retrieve all messages"""
        return self.messages
    
    def get_context_string(self):
        """Format messages as string"""
        return "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in self.messages
        ])
    
    def clear(self):
        """Clear all messages"""
        self.messages = []

# Usage
memory = CustomBufferMemory(max_messages=10)
memory.add_message("user", "Hello")
memory.add_message("assistant", "Hi there!")
print(memory.get_context_string())
```

---

## 3. Conversation Window Memory

```python
from langchain.memory import ConversationBufferWindowMemory

# Only keeps last K messages
window_memory = ConversationBufferWindowMemory(
    k=4,  # Last 4 messages
    memory_key="history",
    return_messages=True
)

conversation = ConversationChain(
    llm=llm,
    memory=window_memory
)

# After many messages, only last 4 are kept
for i in range(10):
    conversation.predict(input=f"Message {i}")

# Only messages 6-9 remain in memory
print(len(window_memory.load_memory_variables({})["history"]))  # 8 (4 pairs)
```

---

## 4. Conversation Summary Memory

```python
from langchain.memory import ConversationSummaryBufferMemory

# Automatically summarizes old messages
summary_memory = ConversationSummaryBufferMemory(
    llm=llm,
    max_token_limit=100,  # Summarize when exceeds this
    memory_key="history",
    return_messages=True
)

conversation = ConversationChain(
    llm=llm,
    memory=summary_memory
)

# Long conversation gets summarized
conversation.predict(input="Tell me about Python" * 10)
conversation.predict(input="Now tell me about JavaScript" * 10)

# View summary
print(summary_memory.moving_summary_buffer)
# "The conversation covered Python and JavaScript programming languages..."
```

### Custom Summarization

```python
class SmartSummaryMemory:
    """Memory with custom summarization logic"""
    
    def __init__(self, llm, max_messages: int = 10):
        self.llm = llm
        self.max_messages = max_messages
        self.messages = []
        self.summary = ""
    
    def add_message(self, role: str, content: str):
        """Add message and summarize if needed"""
        self.messages.append({"role": role, "content": content})
        
        if len(self.messages) > self.max_messages:
            self._summarize_old_messages()
    
    def _summarize_old_messages(self):
        """Summarize oldest messages"""
        # Take oldest half
        to_summarize = self.messages[:len(self.messages)//2]
        
        # Create prompt
        text = "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in to_summarize
        ])
        
        prompt = f"""Summarize this conversation concisely:

{text}

Summary:"""
        
        new_summary = self.llm.predict(prompt)
        
        # Update
        self.summary += "\n" + new_summary if self.summary else new_summary
        self.messages = self.messages[len(self.messages)//2:]
    
    def get_context(self):
        """Get summary + recent messages"""
        recent = "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in self.messages
        ])
        
        if self.summary:
            return f"Previous conversation summary:\n{self.summary}\n\nRecent messages:\n{recent}"
        return recent

# Usage
smart_memory = SmartSummaryMemory(llm=llm, max_messages=6)
```

---

## 5. Entity Memory

Tracks specific entities (people, places, things) mentioned in conversation.

```python
from langchain.memory import ConversationEntityMemory

entity_memory = ConversationEntityMemory(
    llm=llm,
    memory_key="history"
)

conversation = ConversationChain(
    llm=llm,
    memory=entity_memory
)

# Tell system about entities
conversation.predict(input="Alice works at Google as a software engineer")
conversation.predict(input="Bob is Alice's manager")

# System extracts and stores entities
print(entity_memory.entity_store.store)
# {
#     'Alice': 'Software engineer at Google, managed by Bob',
#     'Bob': 'Manager at Google, manages Alice',
#     'Google': 'Company where Alice and Bob work'
# }

# Later queries use entity knowledge
conversation.predict(input="Where does Alice work?")
# "Alice works at Google"
```

### Custom Entity Tracking

```python
class EntityTracker:
    """Track entities and their attributes"""
    
    def __init__(self, llm):
        self.llm = llm
        self.entities = {}  # entity_name → attributes
    
    def extract_entities(self, text: str):
        """Extract entities from text"""
        prompt = f"""Extract entities and their attributes from this text:
"{text}"

Return as JSON: {{"entity_name": {{"attribute": "value"}}}}
"""
        
        # Simplified - in production use JSON parsing
        # Here we manually track
        return {}
    
    def update_entity(self, name: str, attributes: dict):
        """Update or create entity"""
        if name not in self.entities:
            self.entities[name] = {}
        
        self.entities[name].update(attributes)
    
    def get_entity(self, name: str) -> dict:
        """Get entity information"""
        return self.entities.get(name, {})
    
    def get_context_for_entity(self, name: str) -> str:
        """Get formatted context about an entity"""
        if name not in self.entities:
            return f"No information about {name}"
        
        attrs = self.entities[name]
        context = f"Information about {name}:\n"
        for key, value in attrs.items():
            context += f"- {key}: {value}\n"
        
        return context

# Usage
tracker = EntityTracker(llm=llm)
tracker.update_entity("Alice", {"role": "Engineer", "company": "Google"})
tracker.update_entity("Bob", {"role": "Manager", "reports": ["Alice"]})

print(tracker.get_context_for_entity("Alice"))
```

---

## 6. Vector Memory

Semantic memory using vector embeddings.

```python
from langchain.memory import VectorStoreRetrieverMemory
from langchain.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# Create vector store for memory
embeddings = OpenAIEmbeddings()
vectorstore = Chroma(
    collection_name="conversation_memory",
    embedding_function=embeddings
)

# Create memory
vector_memory = VectorStoreRetrieverMemory(
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
)

# Save memories
vector_memory.save_context(
    {"input": "My favorite color is blue"},
    {"output": "Got it!"}
)

vector_memory.save_context(
    {"input": "I love Italian food"},
    {"output": "Italian cuisine is great!"}
)

vector_memory.save_context(
    {"input": "I work as a data scientist"},
    {"output": "Data science is fascinating!"}
)

# Retrieve relevant memories
memories = vector_memory.load_memory_variables(
    {"prompt": "What do I like to eat?"}
)

print(memories)
# Returns: Memory about Italian food (semantically relevant)
```

### Hybrid Memory System

```python
class HybridMemory:
    """Combines buffer + vector memory"""
    
    def __init__(self, llm, vectorstore, buffer_size: int = 5):
        self.llm = llm
        self.vectorstore = vectorstore
        self.buffer_size = buffer_size
        self.recent_messages = []
    
    def add_message(self, role: str, content: str):
        """Add to both buffer and vector store"""
        message = {"role": role, "content": content}
        
        # Add to buffer
        self.recent_messages.append(message)
        if len(self.recent_messages) > self.buffer_size:
            # Move old message to vector store
            old_msg = self.recent_messages.pop(0)
            self.vectorstore.add_texts([old_msg["content"]])
    
    def get_context(self, query: str) -> str:
        """Get relevant context from both sources"""
        # Recent messages (always included)
        recent_context = "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in self.recent_messages
        ])
        
        # Relevant historical messages from vector store
        relevant_docs = self.vectorstore.similarity_search(query, k=3)
        historical_context = "\n".join([doc.page_content for doc in relevant_docs])
        
        # Combine
        if historical_context:
            return f"""Recent conversation:
{recent_context}

Relevant past information:
{historical_context}"""
        
        return recent_context

# Usage
hybrid_memory = HybridMemory(
    llm=llm,
    vectorstore=Chroma(embedding_function=embeddings),
    buffer_size=5
)
```

---

## 7. Database-Backed Memory

### SQLite Persistent Memory

```python
import sqlite3
import json
from datetime import datetime

class DatabaseMemory:
    """Persistent memory using SQLite"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Create tables if they don't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                metadata TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                name TEXT NOT NULL,
                attributes TEXT NOT NULL,
                UNIQUE(session_id, name)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_message(self, session_id: str, role: str, content: str, metadata: dict = None):
        """Save message to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO messages (session_id, role, content, timestamp, metadata)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            session_id,
            role,
            content,
            datetime.now().isoformat(),
            json.dumps(metadata or {})
        ))
        
        conn.commit()
        conn.close()
    
    def get_messages(self, session_id: str, limit: int = None):
        """Retrieve messages for a session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if limit:
            cursor.execute('''
                SELECT role, content, timestamp
                FROM messages
                WHERE session_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
            ''', (session_id, limit))
        else:
            cursor.execute('''
                SELECT role, content, timestamp
                FROM messages
                WHERE session_id = ?
                ORDER BY timestamp ASC
            ''', (session_id,))
        
        messages = cursor.fetchall()
        conn.close()
        
        return [
            {"role": role, "content": content, "timestamp": timestamp}
            for role, content, timestamp in messages
        ]
    
    def update_entity(self, session_id: str, name: str, attributes: dict):
        """Update entity information"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO entities (session_id, name, attributes)
            VALUES (?, ?, ?)
        ''', (session_id, name, json.dumps(attributes)))
        
        conn.commit()
        conn.close()
    
    def get_entity(self, session_id: str, name: str) -> dict:
        """Get entity information"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT attributes
            FROM entities
            WHERE session_id = ? AND name = ?
        ''', (session_id, name))
        
        result = cursor.fetchone()
        conn.close()
        
        return json.loads(result[0]) if result else {}
    
    def clear_session(self, session_id: str):
        """Clear all data for a session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM messages WHERE session_id = ?', (session_id,))
        cursor.execute('DELETE FROM entities WHERE session_id = ?', (session_id,))
        
        conn.commit()
        conn.close()

# Usage
db_memory = DatabaseMemory("conversation_memory.db")

# Save conversation
session_id = "user_12345"
db_memory.add_message(session_id, "user", "Hello!")
db_memory.add_message(session_id, "assistant", "Hi there!")

# Retrieve conversation
messages = db_memory.get_messages(session_id)
for msg in messages:
    print(f"{msg['role']}: {msg['content']}")

# Track entities
db_memory.update_entity(session_id, "user", {"name": "Alice", "plan": "Premium"})
user_info = db_memory.get_entity(session_id, "user")
print(user_info)
```

---

## 8. Memory Optimization

### 8.1 Token-Aware Memory

```python
import tiktoken

class TokenAwareMemory:
    """Memory that respects token limits"""
    
    def __init__(self, max_tokens: int = 4000, model: str = "gpt-4"):
        self.max_tokens = max_tokens
        self.encoding = tiktoken.encoding_for_model(model)
        self.messages = []
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.encoding.encode(text))
    
    def add_message(self, role: str, content: str):
        """Add message, removing old ones if needed"""
        self.messages.append({"role": role, "content": content})
        
        # Calculate total tokens
        total_tokens = sum(
            self._count_tokens(msg["content"])
            for msg in self.messages
        )
        
        # Remove oldest messages if over limit
        while total_tokens > self.max_tokens and len(self.messages) > 1:
            removed = self.messages.pop(0)
            total_tokens -= self._count_tokens(removed["content"])
    
    def get_messages(self):
        """Get all messages within token limit"""
        return self.messages
    
    def get_token_count(self) -> int:
        """Get current token usage"""
        return sum(
            self._count_tokens(msg["content"])
            for msg in self.messages
        )

# Usage
token_memory = TokenAwareMemory(max_tokens=1000)

# Add messages
token_memory.add_message("user", "Long message" * 100)
token_memory.add_message("assistant", "Response" * 50)

print(f"Total tokens: {token_memory.get_token_count()}")
print(f"Messages retained: {len(token_memory.get_messages())}")
```

### 8.2 Importance-Based Memory

```python
class ImportanceMemory:
    """Keeps most important messages"""
    
    def __init__(self, llm, max_messages: int = 10):
        self.llm = llm
        self.max_messages = max_messages
        self.messages = []
    
    def _calculate_importance(self, message: str) -> float:
        """Score message importance (0-1)"""
        # Simple heuristic - in production, use LLM
        importance = 0.5
        
        # Questions are important
        if "?" in message:
            importance += 0.2
        
        # Longer messages might be more important
        if len(message) > 100:
            importance += 0.1
        
        # Contains key information
        keywords = ["name", "email", "important", "urgent"]
        if any(kw in message.lower() for kw in keywords):
            importance += 0.2
        
        return min(1.0, importance)
    
    def add_message(self, role: str, content: str):
        """Add message with importance score"""
        importance = self._calculate_importance(content)
        
        self.messages.append({
            "role": role,
            "content": content,
            "importance": importance
        })
        
        # Keep only most important messages
        if len(self.messages) > self.max_messages:
            # Sort by importance
            self.messages.sort(key=lambda x: x["importance"], reverse=True)
            # Keep top N
            self.messages = self.messages[:self.max_messages]
            # Re-sort by original order
            self.messages.sort(key=lambda x: self.messages.index(x))
    
    def get_messages(self):
        """Get retained messages"""
        return [
            {"role": msg["role"], "content": msg["content"]}
            for msg in self.messages
        ]

# Usage
importance_memory = ImportanceMemory(llm=llm, max_messages=5)
```

---

## 📝 Practice Questions

### Conceptual Questions
1. Compare buffer, window, and summary memory. When to use each?
2. What are the advantages of vector memory over traditional memory?
3. How does entity memory differ from conversation memory?
4. Why is token-aware memory important for production?
5. Explain the trade-offs of database-backed memory.

### Coding Challenges
1. Implement a hybrid memory system combining multiple memory types.
2. Create a database-backed memory with Redis.
3. Build an importance-based memory that uses LLM scoring.
4. Implement conversation summarization with custom logic.
5. Create a token-aware memory with automatic compression.

---

## 🎯 Key Takeaways

- ✅ Buffer memory stores complete history (good for short conversations)
- ✅ Window memory keeps last N messages (good for long conversations)
- ✅ Summary memory compresses old context (most scalable)
- ✅ Entity memory tracks specific facts about people/things
- ✅ Vector memory enables semantic retrieval
- ✅ Database-backed memory persists across sessions
- ✅ Token-aware memory prevents context overflow
- ✅ Hybrid approaches combine multiple memory types
- ✅ Production systems need persistent, optimized memory

---

**[Continue to Chapter 13: Vector Databases in Depth →](./13_Vector_Databases.md)**

---

*[← Previous Chapter](./11_Multi_Agent_Systems.md) | [Back to README](./README.md) | [Next Chapter →](./13_Vector_Databases.md)*
