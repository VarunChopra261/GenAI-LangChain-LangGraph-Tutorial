# Chapter 8: LangChain Agents

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- What agents are and how they differ from chains
- Agent reasoning patterns (ReAct, Plan-and-Execute)
- Types of agents in LangChain
- Agent executors and how they work
- Custom agent creation
- Agent memory and conversation history
- Multi-step reasoning and planning
- Agent toolkits
- Debugging and monitoring agents
- Production agent patterns

---

## 1. What Are Agents?

### Chains vs Agents

```
CHAINS (Predefined Flow):
User Input → Step 1 → Step 2 → Step 3 → Output
             ↓        ↓        ↓
         Fixed    Fixed    Fixed
         
✅ Predictable execution
❌ No dynamic decision making
❌ Cannot adapt to different inputs


AGENTS (Dynamic Decision Making):
User Input → Agent
              ↓
         [Thinks: What do I need to do?]
              ↓
         [Decides: Use Tool A]
              ↓
         [Executes Tool A]
              ↓
         [Thinks: Is this enough?]
              ↓
         [Decides: Need Tool B too]
              ↓
         [Executes Tool B]
              ↓
         [Thinks: Now I can answer]
              ↓
         Final Answer

✅ Dynamic decision making
✅ Adapts to different scenarios
✅ Can use tools as needed
❌ Less predictable
❌ More expensive (more LLM calls)
```

### When to Use Agents

✅ **Use Agents When:**
- Need multi-step reasoning
- Don't know exact steps ahead of time
- Want LLM to decide which tools to use
- Task requires exploration/discovery
- Need to handle diverse user inputs

❌ **Use Chains When:**
- Workflow is fixed and known
- Need predictable execution
- Cost must be minimal
- Simple transformations needed

---

## 2. Agent Architecture

```
┌────────────────────────────────────────────┐
│         AGENT EXECUTION LOOP                │
└────────────────────────────────────────────┘

User Question
    │
    ↓
┌─────────────────────────┐
│     Agent Brain         │
│      (LLM)              │
│                         │
│  Inputs:                │
│  • User question        │
│  • Available tools      │
│  • Previous actions     │
│  • Memory/context       │
└─────────────────────────┘
    │
    ↓
[Decision: What to do next?]
    │
    ├──→ Option 1: Use a tool
    │    │
    │    ↓
    │    ┌───────────────┐
    │    │ Execute Tool  │
    │    └───────────────┘
    │    │
    │    ↓
    │    [Observation: Tool result]
    │    │
    │    └──→ Loop back to Agent Brain
    │
    ├──→ Option 2: Return final answer
    │    │
    │    ↓
    │    Final Response
    │
    └──→ Option 3: Ask for clarification
         │
         ↓
         Clarification Question
```

---

## 3. ReAct Agent (Reasoning + Acting)

### 3.1 ReAct Pattern Explained

```
ReAct = Reasoning + Acting

For each step:
1. Thought: "I need to find X"
2. Action: tool_name("input")
3. Observation: "result from tool"
4. [Repeat or Finish]
```

### 3.2 Basic ReAct Agent

```python
from langchain.agents import create_react_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain import hub

# Define tools
@tool
def search(query: str) -> str:
    """Search for information on the internet"""
    # Simulated search results
    search_results = {
        "python": "Python is a high-level programming language...",
        "langchain": "LangChain is a framework for building LLM applications...",
    }
    
    for key in search_results:
        if key in query.lower():
            return search_results[key]
    
    return "No results found"

@tool
def calculator(expression: str) -> str:
    """Perform mathematical calculations"""
    try:
        result = eval(expression)
        return f"The result is {result}"
    except:
        return "Error in calculation"

# Create tools list
tools = [search, calculator]

# Get ReAct prompt from LangChain hub
prompt = hub.pull("hwchase17/react")

# Create LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

# Create agent
agent = create_react_agent(llm, tools, prompt)

# Create agent executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=10
)

# Execute
result = agent_executor.invoke({
    "input": "What is LangChain and what is 25 * 48?"
})

print(result["output"])
```

**Example Output:**
```
Thought: I need to search for information about LangChain and also calculate 25 * 48
Action: search
Action Input: "langchain"
Observation: LangChain is a framework for building LLM applications...

Thought: Now I need to calculate 25 * 48
Action: calculator
Action Input: "25 * 48"
Observation: The result is 1200

Thought: I now have both pieces of information
Final Answer: LangChain is a framework for building LLM applications. 25 * 48 equals 1200.
```

### 3.3 Custom ReAct Agent with Detailed Logging

```python
from typing import List, Tuple
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool

class DetailedReActAgent:
    """ReAct agent with detailed execution tracking"""
    
    def __init__(self, llm, tools: List[Tool]):
        self.llm = llm
        self.tools = tools
        self.execution_log = []
        
        # Create agent
        prompt = hub.pull("hwchase17/react")
        agent = create_react_agent(llm, tools, prompt)
        
        self.executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            return_intermediate_steps=True,
            max_iterations=10
        )
    
    def run(self, query: str) -> dict:
        """Execute agent and track steps"""
        self.execution_log = []
        
        result = self.executor.invoke({"input": query})
        
        # Parse intermediate steps
        for step in result.get("intermediate_steps", []):
            action, observation = step
            self.execution_log.append({
                "thought": action.log,
                "action": action.tool,
                "action_input": action.tool_input,
                "observation": observation
            })
        
        return {
            "answer": result["output"],
            "steps": self.execution_log,
            "num_steps": len(self.execution_log)
        }
    
    def print_execution_log(self):
        """Pretty print execution log"""
        print("\n" + "="*50)
        print("AGENT EXECUTION LOG")
        print("="*50 + "\n")
        
        for i, step in enumerate(self.execution_log, 1):
            print(f"Step {i}:")
            print(f"  Thought: {step['thought'][:100]}...")
            print(f"  Action: {step['action']}")
            print(f"  Input: {step['action_input']}")
            print(f"  Result: {step['observation'][:100]}...")
            print()

# Usage
agent = DetailedReActAgent(
    llm=ChatOpenAI(model="gpt-4"),
    tools=[search, calculator]
)

result = agent.run("Search for Python and calculate 100 / 5")
agent.print_execution_log()
```

---

## 4. Agent Types in LangChain

### 4.1 Zero-Shot ReAct Agent

Decides which tool to use without examples.

```python
from langchain.agents import initialize_agent, AgentType

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

result = agent.invoke("What's the weather in NYC and calculate 15 * 23?")
```

### 4.2 Conversational ReAct Agent

Agent with memory for multi-turn conversations.

```python
from langchain.memory import ConversationBufferMemory

# Create memory
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# Create conversational agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=True
)

# Multi-turn conversation
response1 = agent.invoke("My name is Alice")
print(response1["output"])

response2 = agent.invoke("What's my name?")
print(response2["output"])  # "Your name is Alice"
```

### 4.3 Structured Input Agent

For tools that need typed, structured inputs.

```python
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

class WeatherInput(BaseModel):
    location: str = Field(description="City name")
    unit: str = Field(description="Temperature unit: celsius or fahrenheit")

def get_weather(location: str, unit: str) -> str:
    """Get weather with structured input"""
    return f"Weather in {location}: 72°{unit[0].upper()}"

weather_tool = StructuredTool.from_function(
    func=get_weather,
    name="weather",
    description="Get weather for a location",
    args_schema=WeatherInput
)

# Create structured agent
agent = initialize_agent(
    tools=[weather_tool],
    llm=llm,
    agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

result = agent.invoke("What's the weather in London in celsius?")
```

### 4.4 Self-Ask with Search Agent

Breaks down questions into sub-questions.

```python
agent = initialize_agent(
    tools=[search],  # Only needs search tool
    llm=llm,
    agent=AgentType.SELF_ASK_WITH_SEARCH,
    verbose=True
)

# Automatically breaks down complex questions
result = agent.invoke(
    "Who is the current president of the country where the Eiffel Tower is located?"
)

# Agent internally:
# 1. "Where is the Eiffel Tower?" → France
# 2. "Who is the president of France?" → Emmanuel Macron
# 3. Final Answer: Emmanuel Macron
```

---

## 5. Plan-and-Execute Agent

### 5.1 How Plan-and-Execute Works

```
REACT AGENT:
Think → Act → Observe → Think → Act → ...
(Decides one step at a time)

PLAN-AND-EXECUTE AGENT:
1. Create full plan upfront
2. Execute each step
3. Revise plan if needed

Better for complex, multi-step tasks
```

### 5.2 Plan-and-Execute Implementation

```python
from langchain.agents import create_plan_and_execute_agent
from langchain_experimental.plan_and_execute import (
    PlanAndExecute,
    load_agent_executor,
    load_chat_planner
)

# Create planner
planner = load_chat_planner(llm)

# Create executor
executor = load_agent_executor(llm, tools, verbose=True)

# Create plan-and-execute agent
plan_and_execute = PlanAndExecute(
    planner=planner,
    executor=executor,
    verbose=True
)

# Complex multi-step query
result = plan_and_execute.invoke(
    "Research the top 3 programming languages in 2024, "
    "calculate the average salary for developers in each, "
    "and create a comparison"
)

# Agent creates plan:
# Step 1: Search for top programming languages in 2024
# Step 2: Search for Python developer salary
# Step 3: Search for JavaScript developer salary
# Step 4: Search for Java developer salary
# Step 5: Calculate average of the three salaries
# Step 6: Create comparison summary
```

---

## 6. Custom Agent Creation

### 6.1 Building a Custom Agent from Scratch

```python
from langchain.agents import BaseSingleActionAgent
from typing import List, Tuple, Any, Union
from langchain.schema import AgentAction, AgentFinish

class SimpleCustomAgent(BaseSingleActionAgent):
    """Custom agent with simple logic"""
    
    tools: List[Tool]
    llm: Any
    
    def plan(
        self,
        intermediate_steps: List[Tuple[AgentAction, str]],
        **kwargs
    ) -> Union[AgentAction, AgentFinish]:
        """Decide what to do next"""
        
        user_input = kwargs["input"]
        
        # Simple decision logic
        if "calculate" in user_input.lower() or any(op in user_input for op in ['+', '-', '*', '/']):
            return AgentAction(
                tool="calculator",
                tool_input=user_input,
                log="Using calculator"
            )
        
        elif "search" in user_input.lower():
            return AgentAction(
                tool="search",
                tool_input=user_input,
                log="Using search"
            )
        
        else:
            # No tool needed, return final answer
            return AgentFinish(
                return_values={"output": f"Processed: {user_input}"},
                log="Finishing"
            )
    
    async def aplan(self, *args, **kwargs):
        """Async version"""
        return self.plan(*args, **kwargs)
    
    @property
    def input_keys(self):
        return ["input"]

# Usage
custom_agent = SimpleCustomAgent(tools=tools, llm=llm)
agent_executor = AgentExecutor(agent=custom_agent, tools=tools, verbose=True)

result = agent_executor.invoke({"input": "calculate 5 * 9"})
```

### 6.2 Agent with Custom Prompt

```python
from langchain.agents import create_react_agent
from langchain.prompts import PromptTemplate

# Custom prompt with specific personality/instructions
custom_prompt = PromptTemplate.from_template("""
You are a helpful AI assistant specialized in data analysis.

You have access to these tools:
{tools}

Tool Names: {tool_names}

Use this format:
Question: the input question
Thought: think about what to do
Action: the action to take (must be one of [{tool_names}])
Action Input: the input to the action
Observation: the result of the action
... (repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Final Answer: the final answer to the original question

Additional Instructions:
- Always explain your reasoning
- Be concise but thorough
- Cite sources when using search
- Double-check calculations

Begin!

Question: {input}
Thought: {agent_scratchpad}
""")

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=custom_prompt
)

executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
```

---

## 7. Agent Toolkits

Pre-built collections of related tools.

### 7.1 SQL Database Toolkit

```python
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent

# Connect to database
db = SQLDatabase.from_uri("sqlite:///example.db")

# Create SQL agent
sql_agent = create_sql_agent(
    llm=llm,
    db=db,
    verbose=True,
    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION
)

# Natural language queries
result = sql_agent.invoke("How many users are in the database?")
result = sql_agent.invoke("What's the average age of users?")
result = sql_agent.invoke("Show me the top 5 customers by purchase amount")

# Agent automatically converts to SQL and executes
```

### 7.2 Python REPL Toolkit

```python
from langchain_experimental.tools import PythonREPLTool
from langchain.agents import create_react_agent

python_tool = PythonREPLTool()

python_agent = initialize_agent(
    tools=[python_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

# Agent can write and execute Python code
result = python_agent.invoke(
    "Create a list of prime numbers up to 100 and calculate their sum"
)
```

### 7.3 Custom Toolkit

```python
from langchain.agents.agent_toolkits import BaseToolkit
from typing import List

class DataAnalysisToolkit(BaseToolkit):
    """Custom toolkit for data analysis"""
    
    def get_tools(self) -> List[Tool]:
        """Return all tools in toolkit"""
        
        @tool
        def load_csv(file_path: str) -> str:
            """Load CSV file and return summary"""
            import pandas as pd
            df = pd.read_csv(file_path)
            return f"Loaded {len(df)} rows, {len(df.columns)} columns"
        
        @tool
        def analyze_column(column_name: str) -> str:
            """Analyze a specific column"""
            # Analysis logic
            return f"Analysis of {column_name}: mean=50, std=10"
        
        @tool
        def create_visualization(chart_type: str) -> str:
            """Create data visualization"""
            return f"Created {chart_type} chart"
        
        return [load_csv, analyze_column, create_visualization]

# Use custom toolkit
toolkit = DataAnalysisToolkit()
tools = toolkit.get_tools()

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

result = agent.invoke("Load data.csv and create a histogram of the age column")
```

---

## 8. Agent Memory Patterns

### 8.1 Conversation Memory

```python
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=True
)

# Conversation 1
agent.invoke("I'm working on a Python project")

# Conversation 2 - agent remembers context
agent.invoke("Can you help me debug it?")  # Knows "it" = Python project
```

### 8.2 Summary Memory

```python
from langchain.memory import ConversationSummaryMemory

summary_memory = ConversationSummaryMemory(
    llm=llm,
    memory_key="chat_history",
    return_messages=True
)

# Automatically summarizes long conversations
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
    memory=summary_memory,
    verbose=True
)
```

### 8.3 Entity Memory

```python
from langchain.memory import ConversationEntityMemory

entity_memory = ConversationEntityMemory(
    llm=llm,
    memory_key="chat_history"
)

# Tracks specific entities mentioned
agent.invoke("Alice is a software engineer at Google")
agent.invoke("What does Alice do?")  # Recalls: software engineer at Google
```

---

## 9. Debugging and Monitoring Agents

### 9.1 Verbose Mode

```python
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True  # Shows all thoughts and actions
)
```

### 9.2 Return Intermediate Steps

```python
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    return_intermediate_steps=True  # Returns all steps taken
)

result = agent_executor.invoke({"input": "Calculate 5 * 9"})

# Examine each step
for step in result["intermediate_steps"]:
    action, observation = step
    print(f"Action: {action.tool}")
    print(f"Input: {action.tool_input}")
    print(f"Output: {observation}\n")
```

### 9.3 Custom Callbacks

```python
from langchain.callbacks.base import BaseCallbackHandler

class AgentMonitorCallback(BaseCallbackHandler):
    """Monitor agent execution"""
    
    def __init__(self):
        self.tool_calls = 0
        self.llm_calls = 0
        self.total_time = 0
    
    def on_tool_start(self, serialized, input_str, **kwargs):
        """Called when tool starts"""
        self.tool_calls += 1
        print(f"🔧 Tool starting: {serialized.get('name')}")
    
    def on_tool_end(self, output, **kwargs):
        """Called when tool ends"""
        print(f"✓ Tool completed: {output[:50]}...")
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        """Called when LLM starts"""
        self.llm_calls += 1
        print(f"🤖 LLM Call #{self.llm_calls}")
    
    def on_agent_action(self, action, **kwargs):
        """Called when agent takes action"""
        print(f"🎯 Action: {action.tool} with input: {action.tool_input}")
    
    def get_stats(self):
        return {
            "tool_calls": self.tool_calls,
            "llm_calls": self.llm_calls
        }

# Use callback
monitor = AgentMonitorCallback()

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    callbacks=[monitor],
    verbose=True
)

result = agent.invoke("What is 5 + 3 and search for Python")
print(f"\nStats: {monitor.get_stats()}")
```

---

## 10. Production Agent Patterns

### 10.1 Error Handling

```python
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=5,  # Prevent infinite loops
    max_execution_time=60,  # Timeout after 60 seconds
    early_stopping_method="generate",  # Generate answer on max iterations
    handle_parsing_errors=True  # Handle LLM output parsing errors
)

try:
    result = agent_executor.invoke({"input": user_query})
except Exception as e:
    print(f"Agent error: {e}")
    # Fallback logic
```

### 10.2 Cost Control

```python
from langchain.callbacks import get_openai_callback

with get_openai_callback() as cb:
    result = agent.invoke("Complex query requiring multiple steps")
    
    print(f"Total Tokens: {cb.total_tokens}")
    print(f"Total Cost: ${cb.total_cost:.4f}")
    
    # Implement cost limits
    if cb.total_cost > 1.0:
        print("Warning: Query exceeded cost threshold")
```

### 10.3 Agent Caching

```python
import hashlib
import json

class CachedAgent:
    """Agent with response caching"""
    
    def __init__(self, agent_executor):
        self.agent = agent_executor
        self.cache = {}
    
    def invoke(self, query: str):
        """Invoke with caching"""
        
        # Create cache key
        cache_key = hashlib.md5(query.encode()).hexdigest()
        
        # Check cache
        if cache_key in self.cache:
            print("→ Returning cached result")
            return self.cache[cache_key]
        
        # Execute agent
        result = self.agent.invoke({"input": query})
        
        # Cache result
        self.cache[cache_key] = result
        
        return result

cached_agent = CachedAgent(agent_executor)
```

---

## 📝 Practice Questions

### Conceptual Questions
1. Explain the difference between ReAct and Plan-and-Execute agents.
2. When would you use a conversational agent vs a zero-shot agent?
3. What are the risks of giving an agent access to powerful tools?
4. How does agent memory work and why is it important?
5. Explain the agent execution loop.

### Coding Challenges
1. Create a ReAct agent with custom tools for web scraping and data analysis.
2. Build a conversational agent that remembers user preferences.
3. Implement a plan-and-execute agent for complex research tasks.
4. Create a custom agent with specific decision-making logic.
5. Build monitoring and cost control systems for production agents.

---

## 🎯 Key Takeaways

- ✅ Agents make dynamic decisions, chains follow fixed paths
- ✅ ReAct pattern: Thought → Action → Observation → Repeat
- ✅ Use conversational agents for multi-turn interactions
- ✅ Plan-and-execute agents better for complex multi-step tasks
- ✅ Always set max_iterations to prevent infinite loops
- ✅ Monitor token usage and costs in production
- ✅ Use callbacks for debugging and observability
- ✅ Agent toolkits provide pre-built tool collections
- ✅ Memory enables context-aware conversations
- ✅ Cache responses to reduce costs and latency

---

**[Continue to Chapter 9: LangGraph Fundamentals →](./09_LangGraph_Fundamentals.md)**

---

*[← Previous Chapter](./07_Tools_and_Function_Calling.md) | [Back to README](./README.md) | [Next Chapter →](./09_LangGraph_Fundamentals.md)*
