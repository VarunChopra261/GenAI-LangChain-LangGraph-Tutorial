# Chapter 10: LangGraph Agent Systems

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- Building agents with LangGraph
- Tool integration in LangGraph workflows
- Interruption and human-in-the-loop patterns
- Checkpointing and persistence
- Streaming in LangGraph
- Agent memory in graphs
- Error handling and retries
- Production-ready agent patterns

---

## 1. Building an Agent with LangGraph

### 1.1 ReAct Agent in LangGraph

```python
from langgraph.graph import StateGraph, END
from lang

chain_openai import ChatOpenAI
from langchain.tools import tool
from typing import TypedDict, List

# Define tools
@tool
def search(query: str) -> str:
    """Search for information"""
    return f"Search results for: {query}"

@tool
def calculator(expression: str) -> str:
    """Calculate mathematical expressions"""
    try:
        return str(eval(expression))
    except:
        return "Error in calculation"

tools = [search, calculator]
tool_dict = {t.name: t for t in tools}

# Agent state
class AgentState(TypedDict):
    messages: List[dict]
    next_action: str

llm = ChatOpenAI(model="gpt-4", temperature=0)

def agent_node(state: AgentState) -> AgentState:
    """Agent decides what to do"""
    messages = state["messages"]
    
    # Create prompt with tools
    tool_descriptions = "\n".join([
        f"- {tool.name}: {tool.description}"
        for tool in tools
    ])
    
    system_msg = f"""You are a helpful AI assistant with access to these tools:
{tool_descriptions}

Respond in this format:
Thought: [your reasoning]
Action: [tool_name or FINISH]
Action Input: [input to tool]
"""
    
    response = llm.predict(system_msg + "\n\n" + messages[-1]["content"])
    
    # Parse response
    if "Action: FINISH" in response:
        return {
            "messages": messages + [{"role": "assistant", "content": response}],
            "next_action": "end"
        }
    else:
        return {
            "messages": messages + [{"role": "assistant", "content": response}],
            "next_action": "execute_tool"
        }

def tool_node(state: AgentState) -> AgentState:
    """Execute the selected tool"""
    last_message = state["messages"][-1]["content"]
    
    # Extract action and input (simplified parsing)
    if "Action:" in last_message:
        lines = last_message.split("\n")
        action = None
        action_input = None
        
        for line in lines:
            if line.startswith("Action:"):
                action = line.split(":", 1)[1].strip()
            elif line.startswith("Action Input:"):
                action_input = line.split(":", 1)[1].strip()
        
        if action and action in tool_dict:
            result = tool_dict[action].invoke(action_input)
            observation = f"Observation: {result}"
            
            return {
                "messages": state["messages"] + [
                    {"role": "system", "content": observation}
                ],
                "next_action": "agent"
            }
    
    return {"next_action": "agent"}

def should_continue(state: AgentState) -> str:
    """Route based on agent decision"""
    return state["next_action"]

# Build graph
workflow = StateGraph(AgentState)

workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)

workflow.set_entry_point("agent")

workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "execute_tool": "tools",
        "end": END
    }
)

workflow.add_edge("tools", "agent")

# Compile
app = workflow.compile()

# Run
result = app.invoke({
    "messages": [{"role": "user", "content": "What is 25 * 48?"}],
    "next_action": ""
})

print(result["messages"][-1]["content"])
```

---

## 2. Tool Integration Patterns

### 2.1 Dynamic Tool Selection

```python
from langchain.tools import tool

@tool
def get_user_data(user_id: str) -> str:
    """Fetch user data"""
    return f"User {user_id}: John Doe, Premium account"

@tool
def send_email(to: str, subject: str) -> str:
    """Send email"""
    return f"Email sent to {to}"

@tool
def create_order(user_id: str, product: str) -> str:
    """Create order"""
    return f"Order created for user {user_id}: {product}"

class ToolAgentState(TypedDict):
    query: str
    selected_tools: List[str]
    results: dict
    final_answer: str

def select_tools(state: ToolAgentState) -> ToolAgentState:
    """Select relevant tools based on query"""
    query = state["query"].lower()
    
    selected = []
    if "user" in query or "account" in query:
        selected.append("get_user_data")
    if "email" in query:
        selected.append("send_email")
    if "order" in query or "buy" in query:
        selected.append("create_order")
    
    return {"selected_tools": selected}

def execute_tools(state: ToolAgentState) -> ToolAgentState:
    """Execute selected tools"""
    results = {}
    
    tool_map = {
        "get_user_data": get_user_data,
        "send_email": send_email,
        "create_order": create_order
    }
    
    for tool_name in state["selected_tools"]:
        if tool_name in tool_map:
            # In real implementation, extract params from query with LLM
            results[tool_name] = "Tool executed successfully"
    
    return {"results": results}

def generate_answer(state: ToolAgentState) -> ToolAgentState:
    """Generate final answer from results"""
    answer = f"Executed {len(state['results'])} tools: {list(state['results'].keys())}"
    return {"final_answer": answer}

# Build workflow
workflow = StateGraph(ToolAgentState)
workflow.add_node("select", select_tools)
workflow.add_node("execute", execute_tools)
workflow.add_node("answer", generate_answer)

workflow.set_entry_point("select")
workflow.add_edge("select", "execute")
workflow.add_edge("execute", "answer")
workflow.add_edge("answer", END)

app = workflow.compile()
```

---

## 3. Interruption and Human-in-the-Loop

### 3.1 Approval Workflow

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END

class ApprovalState(TypedDict):
    action: str
    requires_approval: bool
    approved: bool
    result: str

def analyze_action(state: ApprovalState) -> ApprovalState:
    """Analyze if action needs approval"""
    dangerous_actions = ["delete", "remove", "drop"]
    
    needs_approval = any(
        keyword in state["action"].lower() 
        for keyword in dangerous_actions
    )
    
    return {"requires_approval": needs_approval}

def check_approval_status(state: ApprovalState) -> str:
    """Check if we should proceed"""
    if not state["requires_approval"]:
        return "execute"
    elif state.get("approved", False):
        return "execute"
    else:
        return "wait_approval"

def execute_action(state: ApprovalState) -> ApprovalState:
    """Execute the action"""
    return {"result": f"Executed: {state['action']}"}

# Build graph with checkpointing
workflow = StateGraph(ApprovalState)

workflow.add_node("analyze", analyze_action)
workflow.add_node("execute", execute_action)

workflow.set_entry_point("analyze")

workflow.add_conditional_edges(
    "analyze",
    check_approval_status,
    {
        "execute": "execute",
        "wait_approval": END  # Interrupt here
    }
)

workflow.add_edge("execute", END)

# Compile with memory checkpointer
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# First call - pauses at approval
config = {"configurable": {"thread_id": "user123"}}
result = app.invoke(
    {"action": "delete user account"},
    config
)

print("Waiting for approval...")
print(f"Requires approval: {result['requires_approval']}")

# Human reviews and approves
# Second call - resumes with approval
result = app.invoke(
    {"approved": True},
    config
)

print(f"Result: {result['result']}")
```

### 3.2 Manual Review Points

```python
class ReviewState(TypedDict):
    content: str
    review_step: int
    reviewer_feedback: str
    approved: bool

def generate_content(state: ReviewState) -> ReviewState:
    """Generate content"""
    return {"content": f"Generated content v{state['review_step']}"}

def needs_review(state: ReviewState) -> str:
    """Check if more reviews needed"""
    if state.get("approved", False):
        return "finalize"
    else:
        return "review"

def revise_content(state: ReviewState) -> ReviewState:
    """Revise based on feedback"""
    feedback = state.get("reviewer_feedback", "")
    return {
        "content": f"{state['content']} (revised based on: {feedback})",
        "review_step": state["review_step"] + 1
    }

def finalize_content(state: ReviewState) -> ReviewState:
    """Finalize approved content"""
    return {"content": f"FINAL: {state['content']}"}

# Build review workflow
workflow = StateGraph(ReviewState)

workflow.add_node("generate", generate_content)
workflow.add_node("revise", revise_content)
workflow.add_node("finalize", finalize_content)

workflow.set_entry_point("generate")

workflow.add_conditional_edges(
    "generate",
    needs_review,
    {
        "review": END,  # Pause for human review
        "finalize": "finalize"
    }
)

workflow.add_conditional_edges(
    "revise",
    needs_review,
    {
        "review": END,
        "finalize": "finalize"
    }
)

workflow.add_edge("finalize", END)

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# Review cycle
config = {"configurable": {"thread_id": "doc1"}}

# Initial generation
state = app.invoke({"content": "", "review_step": 1}, config)
print("Content generated, awaiting review...")

# Reviewer provides feedback and rejects
state = app.invoke({
    "reviewer_feedback": "Add more details",
    "approved": False
}, config)

# Revise
state = app.invoke({}, config)
print("Content revised, awaiting review...")

# Reviewer approves
state = app.invoke({"approved": True}, config)
print(f"Final content: {state['content']}")
```

---

## 4. Checkpointing and Persistence

### 4.1 Saving State Between Runs

```python
from langgraph.checkpoint.sqlite import SqliteSaver

class PersistentState(TypedDict):
    step: int
    data: List[str]
    completed: bool

def process_step(state: PersistentState) -> PersistentState:
    """Process one step"""
    step = state["step"]
    return {
        "step": step + 1,
        "data": state["data"] + [f"Step {step} complete"]
    }

def check_completion(state: PersistentState) -> str:
    """Check if workflow complete"""
    if state["step"] >= 5:
        return "end"
    else:
        return "continue"

workflow = StateGraph(PersistentState)
workflow.add_node("process", process_step)
workflow.set_entry_point("process")

workflow.add_conditional_edges(
    "process",
    check_completion,
    {
        "continue": "process",
        "end": END
    }
)

# Use SQLite for persistence
with SqliteSaver.from_conn_string("workflow.db") as checkpointer:
    app = workflow.compile(checkpointer=checkpointer)
    
    config = {"configurable": {"thread_id": "workflow1"}}
    
    # Run partially
    state = app.invoke({"step": 0, "data": [], "completed": False}, config)
    print(f"After first run: Step {state['step']}")
    
    # Can resume later, even after restart
    state = app.invoke(None, config)
    print(f"Resumed: Step {state['step']}")
```

### 4.2 Time Travel Debugging

```python
def get_state_history(app, thread_id: str):
    """Get all historical states"""
    config = {"configurable": {"thread_id": thread_id}}
    
    # Get all checkpoints
    history = []
    for checkpoint in app.checkpointer.list(config):
        history.append(checkpoint)
    
    return history

# View history
history = get_state_history(app, "workflow1")
for i, checkpoint in enumerate(history):
    print(f"Checkpoint {i}: {checkpoint}")
```

---

## 5. Streaming

### 5.1 Stream Node Outputs

```python
class StreamState(TypedDict):
    text: str
    processed_chunks: List[str]

def chunk_text(state: StreamState) -> StreamState:
    """Process text in chunks"""
    text = state["text"]
    chunks = [text[i:i+10] for i in range(0, len(text), 10)]
    return {"processed_chunks": chunks}

def process_chunk(chunk: str) -> str:
    """Process individual chunk"""
    return f"[{chunk}]"

workflow = StateGraph(StreamState)
workflow.add_node("chunk", chunk_text)
workflow.set_entry_point("chunk")
workflow.add_edge("chunk", END)

app = workflow.compile()

# Stream results
for chunk in app.stream({"text": "Hello LangGraph streaming!"}):
    print(f"Streamed: {chunk}")
```

### 5.2 Stream Events

```python
async def stream_with_events(app, input_data):
    """Stream events as they occur"""
    
    async for event in app.astream_events(input_data):
        kind = event["event"]
        
        if kind == "on_chain_start":
            print(f"Starting: {event['name']}")
        elif kind == "on_chain_end":
            print(f"Finished: {event['name']}")
        elif kind == "on_tool_start":
            print(f"Tool started: {event['name']}")
        elif kind == "on_tool_end":
            print(f"Tool finished: {event['name']}")

# Usage with async
# await stream_with_events(app, {"text": "test"})
```

---

## 6. Agent Memory in Graphs

### 6.1 Conversation Memory

```python
from typing import Annotated
from operator import add

class ConversationState(TypedDict):
    messages: Annotated[List[dict], add]  # Accumulates
    user_preferences: dict
    conversation_summary: str

def process_message(state: ConversationState) -> ConversationState:
    """Process user message"""
    last_message = state["messages"][-1]
    
    # Extract preferences
    preferences = state.get("user_preferences", {})
    if "prefer" in last_message["content"].lower():
        preferences["style"] = "formal"
    
    response = {"role": "assistant", "content": "I understand"}
    
    return {
        "messages": [response],
        "user_preferences": preferences
    }

def summarize_conversation(state: ConversationState) -> ConversationState:
    """Periodically summarize"""
    if len(state["messages"]) > 10:
        summary = f"Conversation has {len(state['messages'])} messages"
        return {"conversation_summary": summary}
    return {}

workflow = StateGraph(ConversationState)
workflow.add_node("process", process_message)
workflow.add_node("summarize", summarize_conversation)

workflow.set_entry_point("process")
workflow.add_edge("process", "summarize")
workflow.add_edge("summarize", END)

app = workflow.compile()

# Multi-turn conversation
messages = [
    {"role": "user", "content": "I prefer formal communication"},
    {"role": "user", "content": "Tell me about AI"}
]

for msg in messages:
    result = app.invoke({"messages": [msg]})
    print(f"Preferences: {result.get('user_preferences', {})}")
```

---

## 7. Error Handling and Retries

### 7.1 Retry Logic

```python
class RetryState(TypedDict):
    action: str
    attempt: int
    max_attempts: int
    success: bool
    error: str

def execute_with_retry(state: RetryState) -> RetryState:
    """Execute with potential failure"""
    import random
    
    attempt = state["attempt"]
    
    # Simulate occasional failures
    if random.random() < 0.7 and attempt < 3:  # 70% failure rate
        return {
            "attempt": attempt + 1,
            "success": False,
            "error": f"Attempt {attempt} failed"
        }
    else:
        return {
            "success": True,
            "error": ""
        }

def should_retry(state: RetryState) -> str:
    """Decide if we should retry"""
    if state["success"]:
        return "success"
    elif state["attempt"] >= state["max_attempts"]:
        return "max_attempts"
    else:
        return "retry"

def handle_success(state: RetryState) -> RetryState:
    """Handle successful execution"""
    return {"error": "Action completed successfully"}

def handle_failure(state: RetryState) -> RetryState:
    """Handle max attempts reached"""
    return {"error": f"Failed after {state['attempt']} attempts"}

# Build retry workflow
workflow = StateGraph(RetryState)

workflow.add_node("execute", execute_with_retry)
workflow.add_node("success", handle_success)
workflow.add_node("failure", handle_failure)

workflow.set_entry_point("execute")

workflow.add_conditional_edges(
    "execute",
    should_retry,
    {
        "retry": "execute",  # Loop back
        "success": "success",
        "max_attempts": "failure"
    }
)

workflow.add_edge("success", END)
workflow.add_edge("failure", END)

app = workflow.compile()

result = app.invoke({
    "action": "api_call",
    "attempt": 0,
    "max_attempts": 5,
    "success": False,
    "error": ""
})

print(f"Final state: {result}")
```

---

## 8. Production Agent Patterns

### 8.1 Rate-Limited Agent

```python
from time import time, sleep
from collections import deque

class RateLimitedState(TypedDict):
    query: str
    rate_limit_ok: bool
    response: str

class RateLimiter:
    def __init__(self, max_calls: int, window: int):
        self.max_calls = max_calls
        self.window = window
        self.calls = deque()
    
    def can_proceed(self) -> bool:
        current = time()
        
        # Remove old calls
        while self.calls and self.calls[0] < current - self.window:
            self.calls.popleft()
        
        # Check limit
        if len(self.calls) < self.max_calls:
            self.calls.append(current)
            return True
        return False

limiter = RateLimiter(max_calls=5, window=60)  # 5 per minute

def check_rate_limit(state: RateLimitedState) -> RateLimitedState:
    """Check rate limit"""
    can_proceed = limiter.can_proceed()
    return {"rate_limit_ok": can_proceed}

def process_query(state: RateLimitedState) -> RateLimitedState:
    """Process if rate limit allows"""
    if state["rate_limit_ok"]:
        return {"response": f"Processed: {state['query']}"}
    else:
        return {"response": "Rate limit exceeded, try again later"}

workflow = StateGraph(RateLimitedState)
workflow.add_node("check", check_rate_limit)
workflow.add_node("process", process_query)

workflow.set_entry_point("check")
workflow.add_edge("check", "process")
workflow.add_edge("process", END)

app = workflow.compile()
```

### 8.2 Monitored Agent

```python
from datetime import datetime

class MonitoredState(TypedDict):
    query: str
    start_time: float
    end_time: float
    tokens_used: int
    cost: float
    success: bool

def start_monitoring(state: MonitoredState) -> MonitoredState:
    """Start timing"""
    return {"start_time": time()}

def execute_agent(state: MonitoredState) -> MonitoredState:
    """Execute main agent logic"""
    # Simulated work
    sleep(0.1)
    
    return {
        "tokens_used": 1500,
        "cost": 0.03,
        "success": True
    }

def end_monitoring(state: MonitoredState) -> MonitoredState:
    """Record metrics"""
    end = time()
    duration = end - state["start_time"]
    
    # Log metrics
    log = {
        "timestamp": datetime.now().isoformat(),
        "duration": duration,
        "tokens": state["tokens_used"],
        "cost": state["cost"],
        "success": state["success"]
    }
    
    print(f"Metrics: {log}")
    
    return {"end_time": end}

workflow = StateGraph(MonitoredState)
workflow.add_node("start", start_monitoring)
workflow.add_node("execute", execute_agent)
workflow.add_node("end", end_monitoring)

workflow.set_entry_point("start")
workflow.add_edge("start", "execute")
workflow.add_edge("execute", "end")
workflow.add_edge("end", END)

app = workflow.compile()
```

---

## 📝 Practice Questions

### Conceptual Questions
1. How does interruption work in LangGraph?
2. What's the purpose of checkpointing?
3. Explain the difference between streaming nodes and streaming events.
4. How would you implement a retry mechanism in LangGraph?
5. When would you use human-in-the-loop patterns?

### Coding Challenges
1. Build a ReAct agent using LangGraph with tool integration.
2. Create an approval workflow with checkpointing.
3. Implement a rate-limited agent with monitoring.
4. Build an agent with conversation memory.
5. Create a multi-step agent with error handling and retries.

---

## 🎯 Key Takeaways

- ✅ LangGraph agents offer explicit control over agent behavior
- ✅ Interruption enables human-in-the-loop workflows
- ✅ Checkpointing allows pausing and resuming workflows
- ✅ Streaming provides real-time updates on agent progress
- ✅ State management enables conversation memory
- ✅ Retry logic handles transient failures
- ✅ Rate limiting prevents API abuse
- ✅ Monitoring tracks performance and costs
- ✅ Production agents need error handling and observability

---

**[Continue to Chapter 11: Multi-Agent Systems →](./11_Multi_Agent_Systems.md)**

---

*[← Previous Chapter](./09_LangGraph_Fundamentals.md) | [Back to README](./README.md) | [Next Chapter →](./11_Multi_Agent_Systems.md)*
