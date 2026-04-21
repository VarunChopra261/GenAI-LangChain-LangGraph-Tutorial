# Chapter 18: Real-World Projects

*Complete implementations of production-grade GenAI applications*

---

## Project 1: AI Document Chatbot with RAG

### Architecture
```
User Question
    ↓
Streamlit UI
    ↓
RAG System (LangChain)
    ↓
├→ Vector Store (Pinecone)
├→ GPT-4
└→ Conversational Memory
```

### Complete Implementation
```python
# app.py
import streamlit as st
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Pinecone
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import pinecone

# Initialize
pinecone.init(api_key="your-key", environment="us-east-1")

st.title("📚 AI Document Chatbot")

# File upload
uploaded_file = st.file_uploader("Upload PDF", type=['pdf'])

if uploaded_file:
    # Process document
    with st.spinner("Processing document..."):
        # Save temporarily
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Load and split
        loader = PyPDFLoader("temp.pdf")
        documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        texts = text_splitter.split_documents(documents)
        
        # Create vectorstore
        embeddings = OpenAIEmbeddings()
        vectorstore = Pinecone.from_documents(
            texts,
            embeddings,
            index_name="documents"
        )
        
        # Create chain
        llm = ChatOpenAI(model="gpt-4", temperature=0)
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
            memory=memory,
            return_source_documents=True
        )
        
        st.session_state.qa_chain = qa_chain
    
    st.success("Document processed! Ask questions below.")

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask about your document"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get response
    if "qa_chain" in st.session_state:
        result = st.session_state.qa_chain({"question": prompt})
        
        # Add assistant message
        response = result["answer"]
        st.session_state.messages.append({"role": "assistant", "content": response})
        
        with st.chat_message("assistant"):
            st.markdown(response)
            
            # Show sources
            with st.expander("📄 Sources"):
                for i, doc in enumerate(result["source_documents"]):
                    st.markdown(f"**Source {i+1}:**")
                    st.text(doc.page_content[:300])
```

### Run Instructions
```bash
# Install dependencies
pip install streamlit langchain openai pinecone-client pypdf

# Run app
streamlit run app.py
```

---

## Project 2: Research Assistant Agent

### Features
- Multi-hop reasoning
- Web search integration
- Citation tracking
- Report generation

### Implementation
```python
from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
from langchain.utilities import GoogleSearchAPIWrapper
from langchain.chat_models import ChatOpenAI
from typing import List, Dict

class ResearchAssistant:
    """Multi-hop research with citations"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)
        self.search = GoogleSearchAPIWrapper()
        
        # Define tools
        self.tools = [
            Tool(
                name="Search",
                func=self.search.run,
                description="Search the web for current information"
            )
        ]
        
        # Create agent
        self.agent = initialize_agent(
            self.tools,
            self.llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            return_intermediate_steps=True
        )
        
        self.citations: List[Dict] = []
    
    def research(self, question: str) -> str:
        """Conduct research with citations"""
        
        # Step 1: Break down question
        decomposition_prompt = f"""
        Break down this research question into 3-5 sub-questions:
        {question}
        
        Return as a numbered list.
        """
        
        sub_questions = self.llm.invoke(decomposition_prompt).content.split('\n')
        sub_questions = [q.strip() for q in sub_questions if q.strip()]
        
        # Step 2: Answer each sub-question
        sub_answers = []
        for sq in sub_questions:
            result = self.agent({"input": sq})
            sub_answers.append({
                "question": sq,
                "answer": result["output"],
                "sources": self._extract_sources(result["intermediate_steps"])
            })
        
        # Step 3: Synthesize final answer
        synthesis_prompt = f"""
        Original question: {question}
        
        Sub-questions and answers:
        {self._format_sub_answers(sub_answers)}
        
        Provide a comprehensive answer to the original question, synthesizing the information above.
        Include citations as [1], [2], etc.
        """
        
        final_answer = self.llm.invoke(synthesis_prompt).content
        
        # Step 4: Generate report
        report = self._generate_report(question, final_answer, sub_answers)
        
        return report
    
    def _extract_sources(self, steps: List) -> List[str]:
        """Extract URLs from agent steps"""
        sources = []
        for step in steps:
            if hasattr(step[0], 'tool') and step[0].tool == "Search":
                sources.append(step[1])
        return sources
    
    def _format_sub_answers(self, sub_answers: List[Dict]) -> str:
        """Format for synthesis"""
        formatted = []
        for i, sa in enumerate(sub_answers, 1):
            formatted.append(f"{i}. {sa['question']}")
            formatted.append(f"   Answer: {sa['answer']}")
        return '\n'.join(formatted)
    
    def _generate_report(self, question: str, answer: str, sub_answers: List[Dict]) -> str:
        """Generate formatted report"""
        
        report = f"""
# Research Report

## Question
{question}

## Executive Summary
{answer}

## Detailed Findings

"""
        for i, sa in enumerate(sub_answers, 1):
            report += f"### {i}. {sa['question']}\n\n"
            report += f"{sa['answer']}\n\n"
            
            if sa['sources']:
                report += "**Sources:**\n"
                for j, source in enumerate(sa['sources'], 1):
                    report += f"{j}. {source}\n"
                report += "\n"
        
        return report

# Usage
assistant = ResearchAssistant()
report = assistant.research("What are the latest developments in quantum computing?")
print(report)
```

---

## Project 3: Code Generation Agent

### Features
- Natural language → code
- Code execution
- Error handling and debugging
- Multiple language support

### Implementation
```python
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.chat_models import ChatOpenAI
from langchain.tools import StructuredTool
from langchain.prompts import ChatPromptTemplate
import subprocess
import tempfile
import os

class CodeGenerationAgent:
    """Generate and execute code"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)
        
        # Define tools
        self.tools = [
            StructuredTool.from_function(
                func=self.execute_python,
                name="execute_python",
                description="Execute Python code and return output"
            ),
            StructuredTool.from_function(
                func=self.execute_bash,
                name="execute_bash",
                description="Execute bash commands"
            )
        ]
        
        # Create agent
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a code generation assistant. 
            Generate code based on user requirements.
            Test your code by executing it.
            If there are errors, debug and fix them."""),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}")
        ])
        
        agent = create_openai_tools_agent(self.llm, self.tools, prompt)
        self.agent_executor = AgentExecutor(agent=agent, tools=self.tools, verbose=True)
    
    def execute_python(self, code: str) -> str:
        """Execute Python code safely"""
        
        try:
            # Write to temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                temp_file = f.name
            
            # Execute with timeout
            result = subprocess.run(
                ['python', temp_file],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            # Clean up
            os.unlink(temp_file)
            
            if result.returncode == 0:
                return f"Success:\n{result.stdout}"
            else:
                return f"Error:\n{result.stderr}"
        
        except subprocess.TimeoutExpired:
            return "Error: Code execution timed out"
        except Exception as e:
            return f"Error: {str(e)}"
    
    def execute_bash(self, command: str) -> str:
        """Execute bash command"""
        
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode == 0:
                return f"Success:\n{result.stdout}"
            else:
                return f"Error:\n{result.stderr}"
        
        except Exception as e:
            return f"Error: {str(e)}"
    
    def generate_and_test(self, request: str) -> str:
        """Generate code and test it"""
        
        return self.agent_executor.invoke({"input": request})["output"]

# Usage
agent = CodeGenerationAgent()

# Example 1: Generate data processing script
result = agent.generate_and_test("""
Create a Python script that:
1. Reads a CSV file
2. Calculates summary statistics
3. Creates a bar chart
Test it with sample data.
""")

# Example 2: Web scraping
result = agent.generate_and_test("""
Write a script to scrape the top 10 posts from Hacker News and save to JSON.
Test it to make sure it works.
""")
```

---

## Project 4: Multi-Agent Customer Support

### Architecture
```
Customer Query
    ↓
Supervisor Agent
    ↓
├→ FAQ Agent (simple questions)
├→ Technical Agent (complex tech issues)
├→ Billing Agent (payment issues)
└→ Human Escalation (unresolved)
```

### Implementation
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal, List
from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

class SupportState(TypedDict):
    """State for customer support workflow"""
    query: str
    category: str
    response: str
    resolved: bool
    escalated: bool
    conversation_history: List[dict]

class CustomerSupportSystem:
    """Multi-agent support with escalation"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)
        
        # Build graph
        workflow = StateGraph(SupportState)
        
        # Add nodes
        workflow.add_node("classify", self.classify_query)
        workflow.add_node("faq_agent", self.faq_agent)
        workflow.add_node("technical_agent", self.technical_agent)
        workflow.add_node("billing_agent", self.billing_agent)
        workflow.add_node("escalate", self.escalate_to_human)
        
        # Add edges
        workflow.set_entry_point("classify")
        
        workflow.add_conditional_edges(
            "classify",
            self.route_query,
            {
                "faq": "faq_agent",
                "technical": "technical_agent",
                "billing": "billing_agent"
            }
        )
        
        workflow.add_conditional_edges(
            "faq_agent",
            self.check_resolution,
            {
                "resolved": END,
                "escalate": "escalate"
            }
        )
        
        workflow.add_conditional_edges(
            "technical_agent",
            self.check_resolution,
            {
                "resolved": END,
                "escalate": "escalate"
            }
        )
        
        workflow.add_conditional_edges(
            "billing_agent",
            self.check_resolution,
            {
                "resolved": END,
                "escalate": "escalate"
            }
        )
        
        workflow.add_edge("escalate", END)
        
        self.app = workflow.compile()
    
    def classify_query(self, state: SupportState) -> SupportState:
        """Classify customer query"""
        
        prompt = ChatPromptTemplate.from_template("""
        Classify this customer query into one category:
        - faq (simple questions about products/services)
        - technical (technical issues, bugs, errors)
        - billing (payment, refunds, subscriptions)
        
        Query: {query}
        
        Return only the category name.
        """)
        
        category = self.llm.invoke(
            prompt.format_messages(query=state["query"])
        ).content.strip().lower()
        
        state["category"] = category
        return state
    
    def route_query(self, state: SupportState) -> str:
        """Route to appropriate agent"""
        return state["category"]
    
    def faq_agent(self, state: SupportState) -> SupportState:
        """Handle FAQ queries"""
        
        # Simulated FAQ knowledge base
        faq_context = """
        Common FAQs:
        - Product features: Our product includes X, Y, Z
        - Pricing: Starting at $29/month
        - Free trial: 14 days, no credit card required
        """
        
        prompt = ChatPromptTemplate.from_template("""
        You are a helpful FAQ agent.
        
        Context: {context}
        Query: {query}
        
        Provide a helpful answer. If you cannot answer confidently, say "I need to escalate this."
        """)
        
        response = self.llm.invoke(
            prompt.format_messages(
                context=faq_context,
                query=state["query"]
            )
        ).content
        
        state["response"] = response
        state["resolved"] = "escalate" not in response.lower()
        
        return state
    
    def technical_agent(self, state: SupportState) -> SupportState:
        """Handle technical issues"""
        
        prompt = ChatPromptTemplate.from_template("""
        You are a technical support agent.
        
        Query: {query}
        
        Provide troubleshooting steps. If the issue requires engineering, say "I need to escalate this."
        """)
        
        response = self.llm.invoke(
            prompt.format_messages(query=state["query"])
        ).content
        
        state["response"] = response
        state["resolved"] = "escalate" not in response.lower()
        
        return state
    
    def billing_agent(self, state: SupportState) -> SupportState:
        """Handle billing issues"""
        
        prompt = ChatPromptTemplate.from_template("""
        You are a billing support agent.
        
        Query: {query}
        
        Provide information about billing, refunds, subscriptions.
        If you need to process a refund or modify account, say "I need to escalate this."
        """)
        
        response = self.llm.invoke(
            prompt.format_messages(query=state["query"])
        ).content
        
        state["response"] = response
        state["resolved"] = "escalate" not in response.lower()
        
        return state
    
    def check_resolution(self, state: SupportState) -> Literal["resolved", "escalate"]:
        """Check if query was resolved"""
        return "resolved" if state["resolved"] else "escalate"
    
    def escalate_to_human(self, state: SupportState) -> SupportState:
        """Escalate to human agent"""
        state["escalated"] = True
        state["response"] += "\n\n[Escalated to human agent]"
        return state
    
    def handle_query(self, query: str) -> dict:
        """Handle customer query"""
        
        initial_state = {
            "query": query,
            "category": "",
            "response": "",
            "resolved": False,
            "escalated": False,
            "conversation_history": []
        }
        
        result = self.app.invoke(initial_state)
        
        return {
            "query": result["query"],
            "category": result["category"],
            "response": result["response"],
            "escalated": result.get("escalated", False)
        }

# Usage
support_system = CustomerSupportSystem()

# Test queries
queries = [
    "What features does your product have?",  # FAQ
    "I'm getting an error code 500 when I try to login",  # Technical
    "I want a refund for my subscription"  # Billing
]

for query in queries:
    result = support_system.handle_query(query)
    print(f"\nQuery: {result['query']}")
    print(f"Category: {result['category']}")
    print(f"Response: {result['response']}")
    print(f"Escalated: {result['escalated']}")
```

---

## Project 5: Production RAG API

*See Chapter 14 for complete FastAPI implementation with caching, monitoring, and rate limiting.*

---

## Project 6: Data Analysis Agent

### Implementation
```python
from langchain.agents import create_pandas_dataframe_agent
from langchain.chat_models import ChatOpenAI
import pandas as pd
import matplotlib.pyplot as plt

class DataAnalysisAgent:
    """Analyze data using natural language"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)
        
        # Create agent
        self.agent = create_pandas_dataframe_agent(
            self.llm,
            df,
            verbose=True,
            allow_dangerous_code=True  # For visualization
        )
    
    def analyze(self, query: str):
        """Run analysis query"""
        return self.agent.run(query)
    
    def generate_report(self) -> str:
        """Generate comprehensive report"""
        
        report = "# Data Analysis Report\n\n"
        
        # Basic statistics
        report += "## Summary Statistics\n"
        report += self.analyze("Show summary statistics for all numeric columns")
        report += "\n\n"
        
        # Missing values
        report += "## Missing Values\n"
        report += self.analyze("How many missing values are in each column?")
        report += "\n\n"
        
        # Insights
        report += "## Key Insights\n"
        report += self.analyze("""
        Provide 3-5 key insights from this data:
        1. What are the main patterns?
        2. Are there any anomalies?
        3. What are the most important correlations?
        """)
        
        return report

# Usage
df = pd.read_csv("sales_data.csv")
agent = DataAnalysisAgent(df)

# Interactive queries
print(agent.analyze("What are the top 10 products by revenue?"))
print(agent.analyze("Show monthly sales trend"))
print(agent.analyze("Which region has the highest average order value?"))

# Generate full report
report = agent.generate_report()
with open("analysis_report.md", "w") as f:
    f.write(report)
```

---

## 🎯 Project Summary

| Project | Complexity | Key Technologies | Use Case |
|---------|-----------|------------------|----------|
| Document Chatbot | Beginner | Streamlit, RAG | Chat with PDFs |
| Research Assistant | Intermediate | Multi-hop, Web Search | Automated research |
| Code Generator | Advanced | Code execution, Debugging | Generate & test code |
| Customer Support | Advanced | LangGraph, Multi-agent | Automated support |
| Data Analyst | Intermediate | Pandas, Visualization | Data analysis |

---

**[Continue to Chapter 19: System Design →](./19_System_Design.md)**

*[← Previous Chapter](./15-17_Production_Evaluation_Debugging.md) | [Back to README](./README.md) | [Next Chapter →](./19_System_Design.md)*
