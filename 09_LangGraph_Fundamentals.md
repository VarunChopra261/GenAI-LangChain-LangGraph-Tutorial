# Chapter 9: LangGraph Fundamentals

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- What Langgraph is and why it exists
- State graphs and how they work
- Nodes, edges, and conditional routing
- Building your first LangGraph application
- State management in graphs
- Parallel execution in graphs
- Cycles and loops in workflows
- Graph visualization
- LangGraph vs LangChain agents
- When to use LangGraph

---

## 1. What is LangGraph?

### The Problem with Traditional Agents

```
LANGCHAIN AGENTS:
✅ Good for simple, linear workflows
✅ Easy to get started
❌ Hard to control execution flow
❌ Difficult to debug
❌ Limited flexibility
❌ Can't easily handle loops/cycles
❌ Hard to add human-in-the-loop

Example issue:
Agent decides to use tools in wrong order
→ No easy way to fix the flow
→ Can only change prompts and hope
```

### LangGraph Solution

```
LANGGRAPH:
✅ Explicit control flow as a graph
✅ Easy to visualize and debug
✅ Support for cycles and loops
✅ Human-in-the-loop built-in
✅ Checkpointing and persistence
✅ Parallel execution
✅ Conditional routing

You define:
- Nodes (what to do)
- Edges (order of execution)
- State (data passed between nodes)
```

### Architecture Comparison

```
LANGCHAIN AGENT:                  LANGGRAPH:
    User Input                       User Input
        ↓                                ↓
      Agent ──┐                      ┌────────┐
        ↓     │                      │  Node1 │
      Tool    │                      └────────┘
        ↓     │                           ↓
      Agent ──┘                      ┌────────┐
        ↓                            │  Node2 │←──┐
    Decision?                        └────────┘   │
        ↓                                 ↓       │
      Output                         Condition?   │
                                          ↓       │
                                     ┌────────┐  │
  (Black box)                        │  Node3 │──┘
                                     └────────┘
                                          ↓
                                       Output
                                       
                                  (Explicit, controllable)
```

---

## 2. Core Concepts

### 2.1 State

State is the data passed between nodes.

```python
from typing import TypedDict, Annotated
from operator import add

class GraphState(TypedDict):
    """State schema for the graph"""
    messages: Annotated[list, add]  # List that accumulates
    user_input: str
    response: str
    iteration: int

# State flows through the graph:
# Node1 → updates state → Node2 → updates state → Node3
```

### 2.2 Nodes

Nodes are functions that process state.

```python
def node_function(state: GraphState) -> GraphState:
    """A node in the graph"""
    
    # Get current state
    current_input = state["user_input"]
    
    # Do some processing
    result = f"Processed: {current_input}"
    
    # Update and return state
    return {
        "response": result,
        "iteration": state["iteration"] + 1
    }
```

### 2.3 Edges

Edges define execution flow.

```python
# Regular edge (always go to next node)
graph.add_edge("node1", "node2")

# Conditional edge (choose next node based on condition)
graph.add_conditional_edges(
    "node2",
    decide_next_node,  # Function that returns next node name
    {
        "continue": "node3",
        "end": END
    }
)
```

---

## 3. Your First LangGraph Application

### 3.1 Simple Linear Graph

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

# Define state
class State(TypedDict):
    input: str
    output: str

# Define nodes
def node_1(state: State) -> State:
    """First node"""
    print("Executing Node 1")
    return {"output": f"Node1 processed: {state['input']}"}

def node_2(state: State) -> State:
    """Second node"""
    print("Executing Node 2")
    return {"output": f"Node2 processed: {state['output']}"}

def node_3(state: State) -> State:
    """Third node"""
    print("Executing Node 3")
    return {"output": f"Node3 final: {state['output']}"}

# Create graph
workflow = StateGraph(State)

# Add nodes
workflow.add_node("node1", node_1)
workflow.add_node("node2", node_2)
workflow.add_node("node3", node_3)

# Add edges (define flow)
workflow.set_entry_point("node1")  # Start here
workflow.add_edge("node1", "node2")  # node1 → node2
workflow.add_edge("node2", "node3")  # node2 → node3
workflow.add_edge("node3", END)  # node3 → END

# Compile graph
app = workflow.compile()

# Execute
result = app.invoke({"input": "Hello LangGraph!"})
print(result["output"])
```

**Output:**
```
Executing Node 1
Executing Node 2
Executing Node 3
Node3 final: Node2 processed: Node1 processed: Hello LangGraph!
```

### 3.2 Conditional Routing

```python
from langgraph.graph import StateGraph, END

class State(TypedDict):
    number: int
    result: str

def check_number(state: State) -> State:
    """Initial node"""
    return state

def process_even(state: State) -> State:
    """Process even numbers"""
    return {"result": f"{state['number']} is even"}

def process_odd(state: State) -> State:
    """Process odd numbers"""
    return {"result": f"{state['number']} is odd"}

def route_number(state: State) -> str:
    """Decide which path to take"""
    if state["number"] % 2 == 0:
        return "even"
    else:
        return "odd"

# Build graph
workflow = StateGraph(State)

workflow.add_node("check", check_number)
workflow.add_node("even_path", process_even)
workflow.add_node("odd_path", process_odd)

# Set entry point
workflow.set_entry_point("check")

# Add conditional edges
workflow.add_conditional_edges(
    "check",
    route_number,
    {
        "even": "even_path",
        "odd": "odd_path"
    }
)

# Both paths end
workflow.add_edge("even_path", END)
workflow.add_edge("odd_path", END)

# Compile and run
app = workflow.compile()

print(app.invoke({"number": 4}))  # → even path
print(app.invoke({"number": 7}))  # → odd path
```

---

## 4. Real-World Example: Customer Support Bot

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal
from langchain_openai import ChatOpenAI

class SupportState(TypedDict):
    """State for customer support workflow"""
    user_message: str
    intent: str
    response: str
    requires_human: bool

# Initialize LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

def classify_intent(state: SupportState) -> SupportState:
    """Classify user intent"""
    message = state["user_message"]
    
    prompt = f"""Classify this customer message into one of: 
    - billing
    - technical
    - general
    
    Message: {message}
    
    Respond with only the category."""
    
    intent = llm.predict(prompt).strip().lower()
    return {"intent": intent}

def handle_billing(state: SupportState) -> SupportState:
    """Handle billing questions"""
    prompt = f"""You are a billing support agent. Answer this question:
    {state['user_message']}
    
    Be helpful and concise."""
    
    response = llm.predict(prompt)
    return {
        "response": response,
        "requires_human": False
    }

def handle_technical(state: SupportState) -> SupportState:
    """Handle technical questions"""
    prompt = f"""You are a technical support agent. Answer this question:
    {state['user_message']}
    
    Be technical but clear."""
    
    response = llm.predict(prompt)
    
    # Technical issues might need human escalation
    needs_human = "cannot" in response.lower() or "unable" in response.lower()
    
    return {
        "response": response,
        "requires_human": needs_human
    }

def handle_general(state: SupportState) -> SupportState:
    """Handle general questions"""
    prompt = f"""You are a friendly customer service agent. Answer:
    {state['user_message']}"""
    
    response = llm.predict(prompt)
    return {
        "response": response,
        "requires_human": False
    }

def escalate_to_human(state: SupportState) -> SupportState:
    """Escalate to human agent"""
    return {
        "response": f"I've escalated your request to a human agent. Original response: {state['response']}"
    }

def route_by_intent(state: SupportState) -> str:
    """Route based on classified intent"""
    return state["intent"]

def check_escalation(state: SupportState) -> str:
    """Check if human escalation needed"""
    if state.get("requires_human", False):
        return "escalate"
    else:
        return "end"

# Build the graph
workflow = StateGraph(SupportState)

# Add nodes
workflow.add_node("classify", classify_intent)
workflow.add_node("billing", handle_billing)
workflow.add_node("technical", handle_technical)
workflow.add_node("general", handle_general)
workflow.add_node("escalate", escalate_to_human)

# Set entry point
workflow.set_entry_point("classify")

# Route based on intent
workflow.add_conditional_edges(
    "classify",
    route_by_intent,
    {
        "billing": "billing",
        "technical": "technical",
        "general": "general"
    }
)

# Check for escalation after technical
workflow.add_conditional_edges(
    "technical",
    check_escalation,
    {
        "escalate": "escalate",
        "end": END
    }
)

# Billing and general go directly to END
workflow.add_edge("billing", END)
workflow.add_edge("general", END)
workflow.add_edge("escalate", END)

# Compile
app = workflow.compile()

# Test
queries = [
    "What's my current balance?",
    "My app keeps crashing",
    "What are your business hours?"
]

for query in queries:
    print(f"\n{'='*50}")
    print(f"Query: {query}")
    result = app.invoke({"user_message": query})
    print(f"Intent: {result['intent']}")
    print(f"Response: {result['response'][:100]}...")
    if result.get('requires_human'):
        print("⚠️  Escalated to human")
```

---

## 5. Cycles and Loops

### 5.1 Iterative Refinement Loop

```python
from langgraph.graph import StateGraph, END

class IterativeState(TypedDict):
    content: str
    iteration: int
    max_iterations: int
    quality_score: float

def generate_content(state: IterativeState) -> IterativeState:
    """Generate or refine content"""
    iteration = state["iteration"]
    
    # Simulated generation (use LLM in real implementation)
    content = f"Draft {iteration}: Improved content"
    
    return {
        "content": content,
        "iteration": iteration + 1
    }

def evaluate_quality(state: IterativeState) -> IterativeState:
    """Evaluate content quality"""
    # Simulated evaluation (use LLM in real implementation)
    quality = min(0.5 + (state["iteration"] * 0.2), 1.0)
    
    return {"quality_score": quality}

def should_continue(state: IterativeState) -> str:
    """Decide whether to continue refining"""
    if state["quality_score"] >= 0.9:
        return "end"
    elif state["iteration"] >= state["max_iterations"]:
        return "end"
    else:
        return "continue"

# Build graph with cycle
workflow = StateGraph(IterativeState)

workflow.add_node("generate", generate_content)
workflow.add_node("evaluate", evaluate_quality)

workflow.set_entry_point("generate")
workflow.add_edge("generate", "evaluate")

# Conditional edge creates cycle
workflow.add_conditional_edges(
    "evaluate",
    should_continue,
    {
        "continue": "generate",  # Loop back!
        "end": END
    }
)

app = workflow.compile()

# Execute with max iterations
result = app.invoke({
    "content": "",
    "iteration": 0,
    "max_iterations": 5,
    "quality_score": 0.0
})

print(f"Final content: {result['content']}")
print(f"Quality score: {result['quality_score']}")
print(f"Iterations: {result['iteration']}")
```

---

## 6. Parallel Execution

### 6.1 Parallel Node Execution

```python
from langgraph.graph import StateGraph, END
from typing import List

class ParallelState(TypedDict):
    text: str
    sentiment: str
    entities: List[str]
    summary: str

def analyze_sentiment(state: ParallelState) -> ParallelState:
    """Analyze sentiment (parallel task 1)"""
    # Simulated analysis
    return {"sentiment": "positive"}

def extract_entities(state: ParallelState) -> ParallelState:
    """Extract entities (parallel task 2)"""
    # Simulated extraction
    return {"entities": ["Python", "LangGraph", "AI"]}

def summarize_text(state: ParallelState) -> ParallelState:
    """Summarize text (parallel task 3)"""
    # Simulated summarization
    return {"summary": "Summary of the text"}

def combine_results(state: ParallelState) -> ParallelState:
    """Combine parallel results"""
    result = f"""
    Analysis Complete:
    - Sentiment: {state['sentiment']}
    - Entities: {state['entities']}
    - Summary: {state['summary']}
    """
    return {"summary": result}

# Build graph with parallel execution
workflow = StateGraph(ParallelState)

# Add parallel nodes
workflow.add_node("sentiment", analyze_sentiment)
workflow.add_node("entities", extract_entities)
workflow.add_node("summarize", summarize_text)
workflow.add_node("combine", combine_results)

# Set entry point (fan out to all three)
workflow.set_entry_point("sentiment")
workflow.set_entry_point("entities")
workflow.set_entry_point("summarize")

# All three converge to combine node
workflow.add_edge("sentiment", "combine")
workflow.add_edge("entities", "combine")
workflow.add_edge("summarize", "combine")
workflow.add_edge("combine", END)

app = workflow.compile()

result = app.invoke({"text": "Sample text about Python and AI"})
print(result["summary"])
```

---

## 7. Graph Visualization

### 7.1 Visualizing Your Graph

```python
from IPython.display import Image, display

# Compile graph
app = workflow.compile()

# Generate visualization
try:
    display(Image(app.get_graph().draw_mermaid_png()))
except Exception:
    # Fallback: print mermaid diagram
    print(app.get_graph().draw_mermaid())
```

### 7.2 Understanding Graph Structure

```python
# Get graph information
graph = app.get_graph()

print("Nodes:", graph.nodes)
print("Edges:", graph.edges)

# Inspect individual node
for node in graph.nodes:
    print(f"Node: {node}")
    print(f"  Edges from this node: {graph.edges.get(node, [])}")
```

---

## 8. State Management Patterns

### 8.1 Accumulating State

```python
from typing import Annotated
from operator import add

class AccumulatingState(TypedDict):
    # List that accumulates across nodes
    messages: Annotated[list, add]
    
    # Value that gets overwritten
    current_step: str

def step1(state: AccumulatingState) -> AccumulatingState:
    return {
        "messages": ["Step 1 completed"],
        "current_step": "step1"
    }

def step2(state: AccumulatingState) -> AccumulatingState:
    return {
        "messages": ["Step 2 completed"],  # Adds to list
        "current_step": "step2"  # Overwrites
    }

# After both steps:
# messages = ["Step 1 completed", "Step 2 completed"]
# current_step = "step2"
```

### 8.2 Reducers for Custom Merging

```python
from typing import Annotated

def merge_dicts(a: dict, b: dict) -> dict:
    """Custom merger for dict values"""
    return {**a, **b}

class CustomState(TypedDict):
    data: Annotated[dict, merge_dicts]

# Each node can update different keys in the dict
# They all merge together
```

---

## 9. LangGraph vs LangChain Agents

| Feature | LangChain Agents | LangGraph |
|---------|------------------|-----------|
| **Control Flow** | Automatic (black box) | Explicit (full control) |
| **Debugging** | Difficult | Easy (visualize graph) |
| **Loops/Cycles** | Not supported | Native support |
| **Human-in-Loop** | Hard to implement | Built-in |
| **Parallel Execution** | Limited | Full support |
| **State Management** | Limited | Powerful |
| **Learning Curve** | Easier | Steeper |
| **Use Case** | Simple agents | Complex workflows |

**When to use each:**

**LangChain Agents:**
- Simple, straightforward tasks
- Quick prototyping
- Standard agent patterns
- Don't need fine control

**LangGraph:**
- Complex multi-step workflows
- Need explicit control over execution
- Require loops or cycles
- Human-in-the-loop workflows
- Parallel processing needed
- Production applications

---

## 10. Common Patterns

### 10.1 Human-in-the-Loop

```python
from langgraph.checkpoint.memory import MemorySaver

class HITLState(TypedDict):
    request: str
    approval_needed: bool
    approved: bool
    response: str

def process_request(state: HITLState) -> HITLState:
    """Process user request"""
    # Determine if approval needed
    needs_approval = "delete" in state["request"].lower()
    
    return {
        "approval_needed": needs_approval,
        "response": "Request processed, awaiting approval"
    }

def check_approval(state: HITLState) -> str:
    """Check if approval needed"""
    if state["approval_needed"]:
        return "await_approval"
    else:
        return "execute"

def execute_action(state: HITLState) -> HITLState:
    """Execute if approved or no approval needed"""
    return {"response": "Action executed successfully"}

# Build graph with checkpointing
workflow = StateGraph(HITLState)
workflow.add_node("process", process_request)
workflow.add_node("execute", execute_action)

workflow.set_entry_point("process")
workflow.add_conditional_edges(
    "process",
    check_approval,
    {
        "await_approval": END,  # Pause here
        "execute": "execute"
    }
)
workflow.add_edge("execute", END)

# Compile with memory (enables pausing/resuming)
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# First invocation (request approval)
config = {"configurable": {"thread_id": "1"}}
result = app.invoke(
    {"request": "delete user data", "approved": False},
    config
)

# Later: human approves and resumes
result = app.invoke(
    {"approved": True},
    config
)
```

---

## 📝 Practice Questions

### Conceptual Questions
1. Explain the difference between LangChain agents and LangGraph.
2. What are the three core concepts in LangGraph?
3. How do conditional edges work?
4. When would you use a cycle in your graph?
5. What is the purpose of state in LangGraph?

### Coding Challenges
1. Build a graph that processes documents through multiple analysis steps.
2. Create a conditional workflow that routes based on user input type.
3. Implement an iterative refinement loop with quality checks.
4. Build a parallel processing graph for text analysis.
5. Create a human-in-the-loop approval workflow.

---

## 🎯 Key Takeaways

- ✅ LangGraph provides explicit control over agent workflows
- ✅ State is shared data that flows through the graph
- ✅ Nodes are functions that process state
- ✅ Edges define execution order (regular or conditional)
- ✅ Cycles enable iterative workflows
- ✅ Parallel execution improves performance
- ✅ Visualization helps debug complex workflows
- ✅ Use reducers for custom state merging
- ✅ Choose LangGraph for complex, production workflows
- ✅ LangChain agents better for simple, standard patterns

---

**[Continue to Chapter 10: LangGraph Agent Systems →](./10_LangGraph_Agent_Systems.md)**

---

*[← Previous Chapter](./08_LangChain_Agents.md) | [Back to README](./README.md) | [Next Chapter →](./10_LangGraph_Agent_Systems.md)*
