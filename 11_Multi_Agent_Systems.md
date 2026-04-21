# Chapter 11: Multi-Agent Systems

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- Multi-agent system architectures
- Agent communication patterns
- Hierarchical multi-agent systems  
- Collaborative multi-agent workflows
- Agent coordination strategies
- Supervisor-worker patterns
- Agent handoffs and routing
- Managing shared state across agents
- Production multi-agent patterns

---

## 1. Why Multi-Agent Systems?

### Single Agent vs Multi-Agent

**Single Agent:**
```
User → Agent → [All Tools] → Response
        ↓
     Does everything:
     - Research
     - Analysis  
     - Writing
     - Coding
     - etc.

❌ Overwhelmed with too many responsibilities
❌ Hard to specialize
❌ Difficult to debug
❌ Cannot parallelize work
```

**Multi-Agent:**
```
User → Supervisor Agent
          ↓
    ┌─────┼─────┐
    ↓     ↓     ↓
Researcher  Analyst  Writer
    ↓     ↓     ↓
  [Tools] [Tools] [Tools]
    ↓     ↓     ↓
    └─────┴─────┘
          ↓
      Combined Response

✅ Specialized agents for specific tasks
✅ Parallel execution possible
✅ Easier to debug and improve
✅ Better quality through specialization
```

---

## 2. Multi-Agent Architectures

### 2.1 Sequential (Pipeline)

```
Agent1 → Agent2 → Agent3 → Final Output

Example: Research → Analyze → Write
```

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class PipelineState(TypedDict):
    topic: str
    research_results: str
    analysis: str
    final_report: str

def research_agent(state: PipelineState) -> PipelineState:
    """Agent 1: Research the topic"""
    topic = state["topic"]
    # Simulated research
    results = f"Research on {topic}: Found 10 relevant papers..."
    return {"research_results": results}

def analysis_agent(state: PipelineState) -> PipelineState:
    """Agent 2: Analyze research"""
    research = state["research_results"]
    # Simulated analysis
    analysis = f"Analysis: Key findings from research..."
    return {"analysis": analysis}

def writing_agent(state: PipelineState) -> PipelineState:
    """Agent 3: Write final report"""
    analysis = state["analysis"]
    # Simulated writing
    report = f"Report: Based on analysis, we conclude..."
    return {"final_report": report}

# Build pipeline
workflow = StateGraph(PipelineState)

workflow.add_node("research", research_agent)
workflow.add_node("analyze", analysis_agent)
workflow.add_node("write", writing_agent)

workflow.set_entry_point("research")
workflow.add_edge("research", "analyze")
workflow.add_edge("analyze", "write")
workflow.add_edge("write", END)

app = workflow.compile()

result = app.invoke({"topic": "AI Safety"})
print(result["final_report"])
```

### 2.2 Parallel (Concurrent)

```
            ┌→ Agent1 →┐
User Input →┼→ Agent2  →┼→ Combine → Output
            └→ Agent3 →┘

Example: Multiple perspectives analyzed simultaneously
```

```python
class ParallelState(TypedDict):
    question: str
    agent1_response: str
    agent2_response: str
    agent3_response: str
    combined_result: str

def specialist_agent_1(state: ParallelState) -> ParallelState:
    """Technical specialist"""
    return {"agent1_response": "Technical perspective: ..."}

def specialist_agent_2(state: ParallelState) -> ParallelState:
    """Business specialist"""
    return {"agent2_response": "Business perspective: ..."}

def specialist_agent_3(state: ParallelState) -> ParallelState:
    """User experience specialist"""
    return {"agent3_response": "UX perspective: ..."}

def combine_perspectives(state: ParallelState) -> ParallelState:
    """Combine all agent outputs"""
    combined = f"""
    Technical: {state['agent1_response']}
    Business: {state['agent2_response']}
    UX: {state['agent3_response']}
    """
    return {"combined_result": combined}

workflow = StateGraph(ParallelState)

# All three agents run in parallel
workflow.add_node("tech", specialist_agent_1)
workflow.add_node("business", specialist_agent_2)
workflow.add_node("ux", specialist_agent_3)
workflow.add_node("combine", combine_perspectives)

# Fan-out: All start simultaneously
workflow.set_entry_point("tech")
workflow.set_entry_point("business")
workflow.set_entry_point("ux")

# Fan-in: All converge to combine
workflow.add_edge("tech", "combine")
workflow.add_edge("business", "combine")
workflow.add_edge("ux", "combine")
workflow.add_edge("combine", END)

app = workflow.compile()
```

### 2.3 Supervisor Pattern

```
User → Supervisor Agent
         ↓ (routes task)
    ┌────┼────┐
    ↓    ↓    ↓
Worker1 Worker2 Worker3
    ↓    ↓    ↓
    └────┼────┘
         ↓
    Supervisor (aggregates)
         ↓
      Response
```

```python
from langchain_openai import ChatOpenAI

class SupervisorState(TypedDict):
    task: str
    assigned_agent: str
    worker_result: str
    final_response: str

llm = ChatOpenAI(model="gpt-4", temperature=0)

def supervisor(state: SupervisorState) -> SupervisorState:
    """Supervisor decides which worker to use"""
    task = state["task"]
    
    prompt = f"""You are a supervisor managing specialized agents:
- coder: Writes and debugs code
- researcher: Finds information
- writer: Creates documents

Which agent should handle: "{task}"?
Respond with ONLY the agent name."""
    
    assigned = llm.predict(prompt).strip().lower()
    return {"assigned_agent": assigned}

def coder_agent(state: SupervisorState) -> SupervisorState:
    """Coding specialist"""
    return {"worker_result": f"Code solution for: {state['task']}"}

def researcher_agent(state: SupervisorState) -> SupervisorState:
    """Research specialist"""
    return {"worker_result": f"Research results for: {state['task']}"}

def writer_agent(state: SupervisorState) -> SupervisorState:
    """Writing specialist"""
    return {"worker_result": f"Written content for: {state['task']}"}

def route_to_worker(state: SupervisorState) -> str:
    """Route to appropriate worker"""
    return state["assigned_agent"]

def supervisor_aggregate(state: SupervisorState) -> SupervisorState:
    """Supervisor reviews worker output"""
    return {"final_response": f"Approved: {state['worker_result']}"}

# Build supervisor workflow
workflow = StateGraph(SupervisorState)

workflow.add_node("supervisor", supervisor)
workflow.add_node("coder", coder_agent)
workflow.add_node("researcher", researcher_agent)
workflow.add_node("writer", writer_agent)
workflow.add_node("aggregate", supervisor_aggregate)

workflow.set_entry_point("supervisor")

# Route to workers
workflow.add_conditional_edges(
    "supervisor",
    route_to_worker,
    {
        "coder": "coder",
        "researcher": "researcher",
        "writer": "writer"
    }
)

# All workers return to aggregator
workflow.add_edge("coder", "aggregate")
workflow.add_edge("researcher", "aggregate")
workflow.add_edge("writer", "aggregate")
workflow.add_edge("aggregate", END)

app = workflow.compile()

# Test different tasks
tasks = [
    "Write a function to sort a list",
    "Find information about quantum computing",
    "Draft a blog post about AI"
]

for task in tasks:
    result = app.invoke({"task": task})
    print(f"\nTask: {task}")
    print(f"Assigned to: {result['assigned_agent']}")
    print(f"Result: {result['final_response']}")
```

---

## 3. Agent Communication

### 3.1 Shared State Communication

```python
from typing import Annotated, List
from operator import add

class SharedState(TypedDict):
    messages: Annotated[List[dict], add]  # Accumulates
    current_focus: str
    agents_completed: List[str]

def agent_a(state: SharedState) -> SharedState:
    """Agent A adds to conversation"""
    return {
        "messages": [{"from": "agent_a", "content": "I handled part A"}],
        "agents_completed": ["agent_a"]
    }

def agent_b(state: SharedState) -> SharedState:
    """Agent B sees Agent A's message"""
    previous_messages = state["messages"]
    
    return {
        "messages": [{"from": "agent_b", "content": "I built on agent_a's work"}],
        "agents_completed": state["agents_completed"] + ["agent_b"]
    }

# After both agents:
# messages = [
#     {"from": "agent_a", "content": "..."},
#     {"from": "agent_b", "content": "..."}
# ]
# agents_completed = ["agent_a", "agent_b"]
```

### 3.2 Message Passing

```python
class MessageState(TypedDict):
    inbox: dict  # Agent name → messages for that agent
    outbox: dict  # Agent name → messages from that agent

def agent_send_message(state: MessageState, from_agent: str, to_agent: str, message: str) -> MessageState:
    """Send message from one agent to another"""
    
    inbox = state.get("inbox", {})
    outbox = state.get("outbox", {})
    
    # Add to recipient's inbox
    if to_agent not in inbox:
        inbox[to_agent] = []
    inbox[to_agent].append({"from": from_agent, "message": message})
    
    # Add to sender's outbox
    if from_agent not in outbox:
        outbox[from_agent] = []
    outbox[from_agent].append({"to": to_agent, "message": message})
    
    return {"inbox": inbox, "outbox": outbox}

def agent_read_messages(state: MessageState, agent_name: str) -> List[dict]:
    """Agent reads their messages"""
    inbox = state.get("inbox", {})
    return inbox.get(agent_name, [])
```

---

## 4. Hierarchical Multi-Agent System

```python
class HierarchicalState(TypedDict):
    task: str
    subtasks: List[dict]
    results: List[dict]
    final_output: str

llm = ChatOpenAI(model="gpt-4")

def manager_agent(state: HierarchicalState) -> HierarchicalState:
    """Manager breaks down task into subtasks"""
    task = state["task"]
    
    prompt = f"""Break this task into 3 subtasks:
Task: {task}

Return as JSON list: [{{"subtask": "...", "agent": "coder|researcher|writer"}}]"""
    
    # Simulated subtask breakdown
    subtasks = [
        {"subtask": "Research the topic", "agent": "researcher"},
        {"subtask": "Write code examples", "agent": "coder"},
        {"subtask": "Create documentation", "agent": "writer"}
    ]
    
    return {"subtasks": subtasks}

def worker_agent(state: HierarchicalState, agent_type: str) -> dict:
    """Worker completes assigned subtask"""
    # Find subtasks for this agent
    subtasks = [st for st in state["subtasks"] if st["agent"] == agent_type]
    
    results = []
    for subtask in subtasks:
        result = f"{agent_type} completed: {subtask['subtask']}"
        results.append({"agent": agent_type, "result": result})
    
    return results

def manager_aggregate(state: HierarchicalState) -> HierarchicalState:
    """Manager aggregates worker results"""
    results = state["results"]
    
    final = "Task completed:\n"
    for r in results:
        final += f"- {r['agent']}: {r['result']}\n"
    
    return {"final_output": final}

# Build hierarchical system
workflow = StateGraph(HierarchicalState)

workflow.add_node("manager", manager_agent)
workflow.add_node("researcher", lambda s: {"results": worker_agent(s, "researcher")})
workflow.add_node("coder", lambda s: {"results": worker_agent(s, "coder")})
workflow.add_node("writer", lambda s: {"results": worker_agent(s, "writer")})
workflow.add_node("aggregate", manager_aggregate)

workflow.set_entry_point("manager")

# Fan out to workers
workflow.add_edge("manager", "researcher")
workflow.add_edge("manager", "coder")
workflow.add_edge("manager", "writer")

# Fan in to aggregator
workflow.add_edge("researcher", "aggregate")
workflow.add_edge("coder", "aggregate")
workflow.add_edge("writer", "aggregate")
workflow.add_edge("aggregate", END)

app = workflow.compile()
```

---

## 5. Agent Handoffs

### 5.1 Dynamic Agent Routing

```python
class HandoffState(TypedDict):
    query: str
    current_agent: str
    conversation_history: List[dict]
    resolved: bool

def tier1_agent(state: HandoffState) -> HandoffState:
    """Tier 1 support - handles simple queries"""
    query = state["query"].lower()
    
    # Simple queries handled directly
    if "hours" in query or "location" in query:
        return {
            "conversation_history": [
                {"agent": "tier1", "response": "We're open 9-5 Mon-Fri"}
            ],
            "resolved": True,
            "current_agent": "tier1"
        }
    
    # Complex queries escalate
    return {
        "conversation_history": [
            {"agent": "tier1", "response": "Escalating to tier 2..."}
        ],
        "resolved": False,
        "current_agent": "tier2"
    }

def tier2_agent(state: HandoffState) -> HandoffState:
    """Tier 2 support - handles complex queries"""
    query = state["query"].lower()
    
    if "refund" in query or "technical" in query:
        return {
            "conversation_history": state["conversation_history"] + [
                {"agent": "tier2", "response": "Processing your refund..."}
            ],
            "resolved": True,
            "current_agent": "tier2"
        }
    
    # Extremely complex → specialist
    return {
        "conversation_history": state["conversation_history"] + [
            {"agent": "tier2", "response": "Transferring to specialist..."}
        ],
        "resolved": False,
        "current_agent": "specialist"
    }

def specialist_agent(state: HandoffState) -> HandoffState:
    """Specialist - handles edge cases"""
    return {
        "conversation_history": state["conversation_history"] + [
            {"agent": "specialist", "response": "Specialist resolved issue"}
        ],
        "resolved": True,
        "current_agent": "specialist"
    }

def route_agent(state: HandoffState) -> str:
    """Route to appropriate agent"""
    if state["resolved"]:
        return "end"
    return state["current_agent"]

# Build handoff workflow
workflow = StateGraph(HandoffState)

workflow.add_node("tier1", tier1_agent)
workflow.add_node("tier2", tier2_agent)
workflow.add_node("specialist", specialist_agent)

workflow.set_entry_point("tier1")

# Conditional routing for handoffs
workflow.add_conditional_edges(
    "tier1",
    route_agent,
    {
        "end": END,
        "tier2": "tier2"
    }
)

workflow.add_conditional_edges(
    "tier2",
    route_agent,
    {
        "end": END,
        "specialist": "specialist"
    }
)

workflow.add_edge("specialist", END)

app = workflow.compile()

# Test queries
queries = [
    "What are your business hours?",  # Tier 1
    "I need a refund",  # Tier 2
    "Complex technical issue",  # Specialist
]

for query in queries:
    result = app.invoke({
        "query": query,
        "current_agent": "tier1",
        "conversation_history": [],
        "resolved": False
    })
    
    print(f"\nQuery: {query}")
    for msg in result["conversation_history"]:
        print(f"  {msg['agent']}: {msg['response']}")
```

---

## 6. Collaborative Agents

### 6.1 Debate Pattern

```python
class DebateState(TypedDict):
    topic: str
    arguments_for: List[str]
    arguments_against: List[str]
    synthesis: str
    round: int

def advocate(state: DebateState) -> DebateState:
    """Agent arguing FOR the topic"""
    topic = state["topic"]
    round_num = state["round"]
    
    # Consider previous counter-arguments
    counter_args = state.get("arguments_against", [])
    
    argument = f"Round {round_num} - FOR: The topic is beneficial because..."
    
    return {
        "arguments_for": state.get("arguments_for", []) + [argument],
        "round": round_num
    }

def critic(state: DebateState) -> DebateState:
    """Agent arguing AGAINST the topic"""
    topic = state["topic"]
    round_num = state["round"]
    
    # Consider previous arguments
    for_args = state.get("arguments_for", [])
    
    argument = f"Round {round_num} - AGAINST: However, we must consider..."
    
    return {
        "arguments_against": state.get("arguments_against", []) + [argument],
        "round": round_num + 1
    }

def judge(state: DebateState) -> DebateState:
    """Synthesize both perspectives"""
    for_args = state["arguments_for"]
    against_args = state["arguments_against"]
    
    synthesis = f"""
After {state['round']} rounds of debate:
FOR arguments: {len(for_args)}
AGAINST arguments: {len(against_args)}

Balanced conclusion: ...
"""
    
    return {"synthesis": synthesis}

def should_continue_debate(state: DebateState) -> str:
    """Decide if more debate rounds needed"""
    if state["round"] >= 3:
        return "judge"
    return "continue"

# Build debate workflow
workflow = StateGraph(DebateState)

workflow.add_node("advocate", advocate)
workflow.add_node("critic", critic)
workflow.add_node("judge", judge)

workflow.set_entry_point("advocate")
workflow.add_edge("advocate", "critic")

workflow.add_conditional_edges(
    "critic",
    should_continue_debate,
    {
        "continue": "advocate",  # Loop back
        "judge": "judge"
    }
)

workflow.add_edge("judge", END)

app = workflow.compile()

result = app.invoke({
    "topic": "AI should regulate itself",
    "arguments_for": [],
    "arguments_against": [],
    "synthesis": "",
    "round": 1
})

print(result["synthesis"])
```

---

## 7. Production Multi-Agent Patterns

### 7.1 Agent Pool

```python
from queue import Queue
from typing import Callable

class AgentPool:
    """Pool of worker agents for load balancing"""
    
    def __init__(self, num_agents: int, agent_factory: Callable):
        self.agents = [agent_factory(i) for i in range(num_agents)]
        self.task_queue = Queue()
        self.current_agent = 0
    
    def submit_task(self, task: dict):
        """Submit task to queue"""
        self.task_queue.put(task)
    
    def get_next_agent(self):
        """Round-robin agent selection"""
        agent = self.agents[self.current_agent]
        self.current_agent = (self.current_agent + 1) % len(self.agents)
        return agent
    
    def process_tasks(self):
        """Process all queued tasks"""
        results = []
        
        while not self.task_queue.empty():
            task = self.task_queue.get()
            agent = self.get_next_agent()
            result = agent.process(task)
            results.append(result)
        
        return results

# Usage
def create_agent(agent_id):
    """Factory to create agent instances"""
    class WorkerAgent:
        def __init__(self, id):
            self.id = id
        
        def process(self, task):
            return f"Agent {self.id} processed: {task}"
    
    return WorkerAgent(agent_id)

pool = AgentPool(num_agents=3, agent_factory=create_agent)

# Submit multiple tasks
for i in range(10):
    pool.submit_task(f"task_{i}")

# Process with load balancing
results = pool.process_tasks()
for result in results:
    print(result)
```

---

## 📝 Practice Questions

### Conceptual Questions
1. Compare sequential vs parallel multi-agent architectures.
2. When would you use a supervisor pattern?
3. Explain agent handoffs and when they're useful.
4. What are the benefits of specialized agents?
5. How do you coordinate state across multiple agents?

### Coding Challenges
1. Build a pipeline of 3 specialized agents for document processing.
2. Create a supervisor system that routes tasks to appropriate workers.
3. Implement a debate system with multiple rounds.
4. Build an agent handoff system with escalation tiers.
5. Create a load-balanced agent pool for parallel processing.

---

## 🎯 Key Takeaways

- ✅ Multi-agent systems enable specialization and parallelization
- ✅ Sequential agents form processing pipelines
- ✅ Parallel agents enable concurrent execution
- ✅ Supervisor pattern provides centralized coordination
- ✅ Agent handoffs enable tiered complexity handling
- ✅ Shared state facilitates inter-agent communication
- ✅ Debate patterns generate balanced perspectives
- ✅ Agent pools enable load balancing
- ✅ Hierarchical systems handle complex task decomposition

---

**[Continue to Chapter 12: Memory and State Management →](./12_Memory_and_State_Management.md)**

---

*[← Previous Chapter](./10_LangGraph_Agent_Systems.md) | [Back to README](./README.md) | [Next Chapter →](./12_Memory_and_State_Management.md)*
