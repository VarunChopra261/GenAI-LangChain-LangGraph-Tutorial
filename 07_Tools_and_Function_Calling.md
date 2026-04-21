# Chapter 7: Tools and Function Calling

## 🎯 Learning Objectives

By the end of this chapter, you will understand:

- What tools are and why they're essential
- How to create custom tools
- Function calling with LLMs
- LangChain's built-in tools
- Tool selection and routing
- Structured outputs with function calling
- Error handling in tools
- Async tools for performance
- Production tool patterns
- Tool monitoring and debugging

---

## 1. What Are Tools?

### The Limitation of LLMs

```
User: "What's the weather in New York?"
LLM: "I cannot access real-time data. I don't know the current weather."
     ❌ Can't access external data
     ❌ Can't perform calculations
     ❌ Can't execute actions
```

### LLMs + Tools = Powerful Agents

```
User: "What's the weather in New York?"

System:
1. LLM recognizes it needs weather data
2. LLM calls weather_tool("New York")
3. Tool fetches real data: 72°F, Sunny
4. LLM formats response

LLM: "The current weather in New York is 72°F and sunny."
     ✅ Real-time data
     ✅ Accurate information
     ✅ Actionable
```

### Tool Architecture

```
┌─────────────────────────────────────────────┐
│          TOOL-AUGMENTED LLM FLOW            │
└─────────────────────────────────────────────┘

User Query
    │
    ↓
┌─────────────┐
│    LLM      │  Analyzes query
└─────────────┘  Determines if tool needed
    │
    ↓
Does query need external data/action?
    │
    ├─→ YES ──→ ┌──────────────┐
    │           │ Select Tool  │
    │           └──────────────┘
    │                  │
    │                  ↓
    │           ┌──────────────┐
    │           │ Execute Tool │ (Weather API, Calculator, Database, etc.)
    │           └──────────────┘
    │                  │
    │                  ↓
    │           ┌──────────────┐
    │           │Tool Response │
    │           └──────────────┘
    │                  │
    │←─────────────────┘
    │
    ↓
┌─────────────┐
│    LLM      │  Formats final response
└─────────────┘
    │
    ↓
User Response
```

---

## 2. Creating Custom Tools

### 2.1 Simple Tool with @tool Decorator

```python
from langchain.tools import tool

@tool
def calculator(expression: str) -> str:
    """
    Evaluates a mathematical expression.
    
    Args:
        expression: A mathematical expression like "2 + 2" or "10 * 5"
    
    Returns:
        The result of the calculation
    """
    try:
        result = eval(expression)
        return f"The answer is {result}"
    except Exception as e:
        return f"Error: {e}"

# Tool automatically has:
# - Name: "calculator"
# - Description: from docstring
# - Input schema: from type hints

print(calculator.name)  # "calculator"
print(calculator.description)  # "Evaluates a mathematical expression..."
print(calculator.invoke("5 * 7"))  # "The answer is 35"
```

### 2.2 Structured Tool with Multiple Inputs

```python
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    query: str = Field(description="The search query")
    max_results: int = Field(default=5, description="Maximum results to return")

def search_web(query: str, max_results: int = 5) -> str:
    """Search the web for information"""
    # Simulated search
    results = [
        f"Result {i+1} for '{query}'" 
        for i in range(max_results)
    ]
    return "\n".join(results)

search_tool = StructuredTool.from_function(
    func=search_web,
    name="web_search",
    description="Search the web for current information",
    args_schema=SearchInput
)

result = search_tool.invoke({"query": "Python tutorials", "max_results": 3})
print(result)
```

### 2.3 Tool with Rich Metadata

```python
from langchain.tools import Tool

def get_stock_price(ticker: str) -> str:
    """Get current stock price"""
    # Simulated API call
    prices = {
        "AAPL": "$182.50",
        "GOOGL": "$142.30",
        "MSFT": "$378.90"
    }
    return prices.get(ticker.upper(), "Unknown ticker")

stock_tool = Tool(
    name="get_stock_price",
    func=get_stock_price,
    description="Get the current stock price for a given ticker symbol. Input should be a stock ticker like 'AAPL' or 'GOOGL'.",
    return_direct=False,  # Return to agent, not user
    verbose=True  # Enable logging
)

price = stock_tool.invoke("AAPL")
print(price)
```

### 2.4 Class-Based Tools

```python
from langchain.tools import BaseTool
from typing import Optional

class WeatherTool(BaseTool):
    name = "weather"
    description = "Get current weather for a location. Input should be a city name."
    
    api_key: Optional[str] = None
    
    def _run(self, location: str) -> str:
        """Synchronous execution"""
        # Simulated weather API call
        weather_data = {
            "New York": "72°F, Sunny",
            "London": "15°C, Rainy",
            "Tokyo": "25°C, Cloudy"
        }
        return weather_data.get(location, "Weather data not available")
    
    async def _arun(self, location: str) -> str:
        """Asynchronous execution"""
        # For async API calls
        return self._run(location)

weather = WeatherTool(api_key="your-api-key")
result = weather.invoke("New York")
print(result)
```

---

## 3. Function Calling with OpenAI

### 3.1 Basic Function Calling

```python
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage
import json

# Define the function
functions = [
    {
        "name": "get_weather",
        "description": "Get the current weather in a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city name, e.g., San Francisco"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit"
                }
            },
            "required": ["location"]
        }
    }
]

# Create LLM with functions
llm = ChatOpenAI(model="gpt-4", temperature=0)

# User query
message = HumanMessage(content="What's the weather in Boston?")

# LLM response includes function call
response = llm.predict_messages(
    [message],
    functions=functions
)

print(response)
# AIMessage(
#     content='',
#     additional_kwargs={
#         'function_call': {
#             'name': 'get_weather',
#             'arguments': '{"location": "Boston", "unit": "fahrenheit"}'
#         }
#     }
# )
```

### 3.2 Executing Function Calls

```python
def execute_function_call(function_call):
    """Execute the function call returned by LLM"""
    
    function_name = function_call["name"]
    arguments = json.loads(function_call["arguments"])
    
    if function_name == "get_weather":
        location = arguments["location"]
        unit = arguments.get("unit", "fahrenheit")
        
        # Simulated API call
        temp = "72" if unit == "fahrenheit" else "22"
        return f"The weather in {location} is {temp}°{unit[0].upper()}"
    
    return "Function not found"

# Full flow
llm = ChatOpenAI(model="gpt-4")
messages = [HumanMessage(content="What's the weather in Paris?")]

# Get function call from LLM
response = llm.predict_messages(messages, functions=functions)

if response.additional_kwargs.get("function_call"):
    # Execute the function
    function_call = response.additional_kwargs["function_call"]
    result = execute_function_call(function_call)
    
    print(f"Function result: {result}")
    
    # Send result back to LLM for final response
    messages.append(response)
    messages.append(HumanMessage(content=result))
    
    final_response = llm.predict_messages(messages)
    print(f"Final answer: {final_response.content}")
```

### 3.3 Multiple Functions

```python
functions = [
    {
        "name": "search_web",
        "description": "Search the web for information",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "calculate",
        "description": "Perform mathematical calculations",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression"}
            },
            "required": ["expression"]
        }
    },
    {
        "name": "get_date",
        "description": "Get the current date and time",
        "parameters": {"type": "object", "properties": {}}
    }
]

# LLM will choose appropriate function
queries = [
    "What is 25 * 48?",
    "What's today's date?",
    "Who won the World Cup in 2022?"
]

for query in queries:
    response = llm.predict_messages(
        [HumanMessage(content=query)],
        functions=functions
    )
    
    if "function_call" in response.additional_kwargs:
        func = response.additional_kwargs["function_call"]["name"]
        print(f"Query: {query}")
        print(f"→ Selected function: {func}\n")
```

---

## 4. LangChain Built-in Tools

### 4.1 Web Search Tools

```python
# Requires: pip install google-search-results
from langchain.tools import Tool
from langchain_community.utilities import SerpAPIWrapper

# Google Search via SerpAPI
search = SerpAPIWrapper()

search_tool = Tool(
    name="google_search",
    description="Search Google for recent information",
    func=search.run
)

result = search_tool.invoke("latest AI news")
print(result)
```

### 4.2 Python REPL Tool

```python
from langchain_experimental.tools import PythonREPLTool

python_repl = PythonREPLTool()

# Execute Python code
result = python_repl.invoke("""
import numpy as np
data = [1, 2, 3, 4, 5]
mean = np.mean(data)
std = np.std(data)
f"Mean: {mean}, Std: {std}"
""")

print(result)
```

### 4.3 File System Tools

```python
from langchain.tools.file_management import (
    ReadFileTool,
    WriteFileTool,
    ListDirectoryTool
)

# Read file
read_tool = ReadFileTool()
content = read_tool.invoke("data.txt")

# Write file
write_tool = WriteFileTool()
write_tool.invoke({"file_path": "output.txt", "text": "Hello!"})

# List directory
list_tool = ListDirectoryTool()
files = list_tool.invoke("./documents")
```

### 4.4 Database Tools

```python
from langchain_community.utilities import SQLDatabase
from langchain_community.tools.sql_database.tool import QuerySQLDataBaseTool

# Connect to database
db = SQLDatabase.from_uri("sqlite:///example.db")

# Create tools
query_tool = QuerySQLDataBaseTool(db=db)

# Execute query
result = query_tool.invoke("SELECT * FROM users LIMIT 5")
print(result)
```

---

## 5. Tool Selection and Routing

### 5.1 Simple Tool Router

```python
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from typing import List

@tool
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b

@tool
def weather(location: str) -> str:
    """Get weather for a location"""
    return f"Weather in {location}: Sunny, 72°F"

class ToolRouter:
    """Routes queries to appropriate tools"""
    
    def __init__(self, tools: List):
        self.tools = {tool.name: tool for tool in tools}
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)
    
    def route(self, query: str):
        """Determine which tool to use"""
        
        # Create tool descriptions
        tool_descriptions = "\n".join([
            f"- {name}: {tool.description}"
            for name, tool in self.tools.items()
        ])
        
        prompt = f"""Given the user query, determine which tool to use.

Available tools:
{tool_descriptions}

User query: {query}

Respond with ONLY the tool name, nothing else."""
        
        tool_name = self.llm.predict(prompt).strip()
        
        if tool_name in self.tools:
            return tool_name, self.tools[tool_name]
        else:
            return None, None

# Usage
tools = [add, multiply, weather]
router = ToolRouter(tools)

queries = [
    "What is 5 + 3?",
    "What's 4 times 7?",
    "How's the weather in Seattle?"
]

for query in queries:
    tool_name, tool = router.route(query)
    print(f"Query: {query}")
    print(f"→ Selected: {tool_name}\n")
```

### 5.2 Conditional Tool Execution

```python
from langchain.tools import tool
from typing import Optional

@tool
def expensive_tool(query: str) -> str:
    """An expensive API call"""
    return f"Expensive result for: {query}"

@tool
def cheap_tool(query: str) -> str:
    """A cheap local operation"""
    return f"Cheap result for: {query}"

class SmartToolExecutor:
    """Execute tools with cost awareness"""
    
    def __init__(self):
        self.query_cache = {}
        self.cost_limit = 100
        self.current_cost = 0
    
    def execute(self, tool_name: str, query: str) -> Optional[str]:
        """Execute tool with cost tracking"""
        
        # Check cache
        cache_key = f"{tool_name}:{query}"
        if cache_key in self.query_cache:
            print("→ Returning cached result")
            return self.query_cache[cache_key]
        
        # Check cost limit
        tool_cost = 10 if "expensive" in tool_name else 1
        
        if self.current_cost + tool_cost > self.cost_limit:
            return f"Cost limit reached. Cannot execute {tool_name}"
        
        # Execute tool
        if tool_name == "expensive_tool":
            result = expensive_tool.invoke(query)
        elif tool_name == "cheap_tool":
            result = cheap_tool.invoke(query)
        else:
            return "Unknown tool"
        
        # Update tracking
        self.current_cost += tool_cost
        self.query_cache[cache_key] = result
        
        print(f"→ Executed {tool_name} (cost: {tool_cost}, total: {self.current_cost})")
        return result

# Usage
executor = SmartToolExecutor()

executor.execute("cheap_tool", "test1")
executor.execute("cheap_tool", "test1")  # Cached
executor.execute("expensive_tool", "test2")
```

---

## 6. Structured Outputs

### 6.1 Pydantic Models as Function Schemas

```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from typing import List

class PersonInfo(BaseModel):
    """Information about a person"""
    name: str = Field(description="Person's full name")
    age: int = Field(description="Person's age")
    occupation: str = Field(description="Person's occupation")
    skills: List[str] = Field(description="List of skills")

llm = ChatOpenAI(model="gpt-4")

# Extract structured data
text = "John Smith is a 35-year-old software engineer. He knows Python, JavaScript, and SQL."

response = llm.with_structured_output(PersonInfo).invoke(text)

print(type(response))  # PersonInfo
print(response.name)   # "John Smith"
print(response.age)    # 35
print(response.skills) # ["Python", "JavaScript", "SQL"]
```

### 6.2 Multiple Structured Outputs

```python
from typing import Union

class WeatherQuery(BaseModel):
    """Query about weather"""
    location: str
    date: Optional[str] = None

class MathQuery(BaseModel):
    """Mathematical calculation"""
    expression: str
    operation: str  # "calculate", "solve", "simplify"

class GeneralQuery(BaseModel):
    """General question"""
    question: str

QueryType = Union[WeatherQuery, MathQuery, GeneralQuery]

def classify_and_extract(user_input: str) -> QueryType:
    """Classify query type and extract structured data"""
    
    llm = ChatOpenAI(model="gpt-4")
    
    # LLM determines which schema to use
    # Implementation would use function calling to select appropriate type
    
    # Example outputs:
    # "What's the weather in NYC?" → WeatherQuery(location="NYC")
    # "Calculate 25 * 48" → MathQuery(expression="25 * 48", operation="calculate")
    # "Who invented Python?" → GeneralQuery(question="Who invented Python?")
    
    pass
```

---

## 7. Error Handling in Tools

### 7.1 Robust Tool Implementation

```python
from langchain.tools import tool
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@tool
def robust_api_call(endpoint: str) -> str:
    """
    Make an API call with proper error handling
    
    Args:
        endpoint: API endpoint to call
    """
    import requests
    from requests.exceptions import Timeout, ConnectionError
    
    max_retries = 3
    timeout = 5
    
    for attempt in range(max_retries):
        try:
            logger.info(f"Attempt {attempt + 1}/{max_retries}")
            
            response = requests.get(
                endpoint,
                timeout=timeout
            )
            response.raise_for_status()
            
            logger.info("API call successful")
            return response.json()
            
        except Timeout:
            logger.warning(f"Timeout on attempt {attempt + 1}")
            if attempt == max_retries - 1:
                return "Error: API call timed out after multiple attempts"
                
        except ConnectionError:
            logger.warning(f"Connection error on attempt {attempt + 1}")
            if attempt == max_retries - 1:
                return "Error: Could not connect to API"
                
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return f"Error: {str(e)}"
    
    return "Error: Maximum retries exceeded"

# Usage
result = robust_api_call.invoke("https://api.example.com/data")
```

### 7.2 Tool Validation

```python
from pydantic import BaseModel, Field, validator
from langchain.tools import StructuredTool

class EmailInput(BaseModel):
    """Email sending parameters"""
    to: str = Field(description="Recipient email")
    subject: str = Field(description="Email subject")
    body: str = Field(description="Email body")
    
    @validator('to')
    def validate_email(cls, v):
        """Validate email format"""
        import re
        pattern = r'^[\w\.-]+@[\w\.-]+\.\w+$'
        if not re.match(pattern, v):
            raise ValueError('Invalid email format')
        return v
    
    @validator('subject')
    def validate_subject(cls, v):
        """Validate subject length"""
        if len(v) > 100:
            raise ValueError('Subject too long (max 100 chars)')
        return v

def send_email(to: str, subject: str, body: str) -> str:
    """Send email"""
    # Simulated email sending
    return f"Email sent to {to}"

email_tool = StructuredTool.from_function(
    func=send_email,
    name="send_email",
    description="Send an email",
    args_schema=EmailInput
)

# Valid input
result = email_tool.invoke({
    "to": "user@example.com",
    "subject": "Test",
    "body": "Hello!"
})

# Invalid input will raise validation error
try:
    email_tool.invoke({
        "to": "invalid-email",
        "subject": "Test",
        "body": "Hello!"
    })
except Exception as e:
    print(f"Validation error: {e}")
```

---

## 8. Async Tools for Performance

### 8.1 Async Tool Implementation

```python
from langchain.tools import tool
import asyncio
import aiohttp

@tool
async def async_fetch_url(url: str) -> str:
    """Asynchronously fetch URL content"""
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            return await response.text()

@tool
async def async_fetch_multiple(urls: list) -> list:
    """Fetch multiple URLs concurrently"""
    tasks = [async_fetch_url.ainvoke(url) for url in urls]
    results = await asyncio.gather(*tasks)
    return results

# Usage
async def main():
    urls = [
        "https://example.com",
        "https://example.org",
        "https://example.net"
    ]
    
    results = await async_fetch_multiple.ainvoke(urls)
    print(f"Fetched {len(results)} URLs")

# asyncio.run(main())
```

### 8.2 Parallel Tool Execution

```python
from langchain.tools import tool
import asyncio

@tool
async def analyze_sentiment(text: str) -> str:
    """Analyze sentiment (simulated delay)"""
    await asyncio.sleep(1)
    return "positive"

@tool
async def extract_entities(text: str) -> list:
    """Extract entities (simulated delay)"""
    await asyncio.sleep(1)
    return ["Python", "LangChain"]

@tool
async def summarize_text(text: str) -> str:
    """Summarize text (simulated delay)"""
    await asyncio.sleep(1)
    return "Summary of text"

async def process_text_parallel(text: str):
    """Process text with multiple tools in parallel"""
    
    # Sequential: 3 seconds
    # sentiment = await analyze_sentiment.ainvoke(text)
    # entities = await extract_entities.ainvoke(text)
    # summary = await summarize_text.ainvoke(text)
    
    # Parallel: 1 second
    results = await asyncio.gather(
        analyze_sentiment.ainvoke(text),
        extract_entities.ainvoke(text),
        summarize_text.ainvoke(text)
    )
    
    return {
        "sentiment": results[0],
        "entities": results[1],
        "summary": results[2]
    }

# asyncio.run(process_text_parallel("Sample text"))
```

---

## 9. Production Tool Patterns

### 9.1 Tool Monitoring

```python
from langchain.tools import tool
from typing import Dict
import time
import logging

class ToolMonitor:
    """Monitor tool usage and performance"""
    
    def __init__(self):
        self.metrics = {}
        self.logger = logging.getLogger(__name__)
    
    def track_execution(self, tool_name: str, execution_time: float, success: bool):
        """Track tool execution metrics"""
        if tool_name not in self.metrics:
            self.metrics[tool_name] = {
                "calls": 0,
                "successes": 0,
                "failures": 0,
                "total_time": 0.0,
                "avg_time": 0.0
            }
        
        metrics = self.metrics[tool_name]
        metrics["calls"] += 1
        metrics["total_time"] += execution_time
        metrics["avg_time"] = metrics["total_time"] / metrics["calls"]
        
        if success:
            metrics["successes"] += 1
        else:
            metrics["failures"] += 1
        
        self.logger.info(
            f"{tool_name}: {execution_time:.3f}s, "
            f"Success: {success}, "
            f"Total calls: {metrics['calls']}"
        )
    
    def get_report(self) -> Dict:
        """Get monitoring report"""
        return self.metrics

# Create monitored tool
monitor = ToolMonitor()

@tool
def monitored_tool(input: str) -> str:
    """A tool with monitoring"""
    start_time = time.time()
    success = True
    
    try:
        # Tool logic
        result = f"Processed: {input}"
        return result
    except Exception as e:
        success = False
        raise
    finally:
        execution_time = time.time() - start_time
        monitor.track_execution("monitored_tool", execution_time, success)

# Usage
monitored_tool.invoke("test input")
print(monitor.get_report())
```

### 9.2 Tool Rate Limiting

```python
from langchain.tools import tool
import time
from collections import deque

class RateLimiter:
    """Rate limit tool executions"""
    
    def __init__(self, max_calls: int, time_window: int):
        """
        Args:
            max_calls: Maximum calls allowed
            time_window: Time window in seconds
        """
        self.max_calls = max_calls
        self.time_window = time_window
        self.calls = deque()
    
    def is_allowed(self) -> bool:
        """Check if call is allowed"""
        current_time = time.time()
        
        # Remove old calls outside time window
        while self.calls and self.calls[0] < current_time - self.time_window:
            self.calls.popleft()
        
        # Check if we can make a new call
        if len(self.calls) < self.max_calls:
            self.calls.append(current_time)
            return True
        
        return False
    
    def time_until_next_call(self) -> float:
        """Time to wait before next call is allowed"""
        if not self.calls:
            return 0.0
        
        oldest_call = self.calls[0]
        wait_time = (oldest_call + self.time_window) - time.time()
        return max(0.0, wait_time)

# Create rate-limited tool
limiter = RateLimiter(max_calls=3, time_window=60)  # 3 calls per minute

@tool
def rate_limited_api_call(query: str) -> str:
    """API call with rate limiting"""
    
    if not limiter.is_allowed():
        wait_time = limiter.time_until_next_call()
        return f"Rate limit exceeded. Try again in {wait_time:.0f} seconds."
    
    # Make actual API call
    return f"API result for: {query}"

# Test rate limiting
for i in range(5):
    result = rate_limited_api_call.invoke(f"query {i}")
    print(result)
```

---

## 📝 Practice Questions

### Conceptual Questions
1. What's the difference between a simple tool and a structured tool?
2. How does function calling work with LLMs?
3. Why would you use async tools instead of sync tools?
4. Explain the benefits of tool monitoring.
5. What are the trade-offs of allowing an LLM access to powerful tools?

### Coding Challenges
1. Create a tool that fetches and parses weather data from an API.
2. Build a file system tool that can read, write, and list files safely.
3. Implement a database query tool with SQL injection protection.
4. Create a tool router that selects the best tool based on the query.
5. Build a monitoring system that tracks tool performance and costs.

---

## 🎯 Key Takeaways

- ✅ Tools extend LLM capabilities with external data and actions
- ✅ Use `@tool` decorator for simple tools, `BaseTool` for complex ones
- ✅ Function calling lets LLMs request structured data
- ✅ Always validate inputs and handle errors in tools
- ✅ Use async tools for I/O-bound operations (APIs, databases)
- ✅ Monitor tool usage for debugging and optimization
- ✅ Implement rate limiting to prevent API abuse
- ✅ Cache tool results when appropriate to reduce costs

---

**[Continue to Chapter 8: LangChain Agents →](./08_LangChain_Agents.md)**

---

*[← Previous Chapter](./06_Retrieval_Augmented_Generation.md) | [Back to README](./README.md) | [Next Chapter →](./08_LangChain_Agents.md)*
