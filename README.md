<div align="center">
  
  <img src="https://raw.githubusercontent.com/langchain-ai/langchain/master/docs/static/img/langchain_logo.png" alt="LangChain Logo" width="120" /> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://langchain-ai.github.io/langgraph/static/img/langgraph_logo.svg" alt="LangGraph Logo" width="120" />

  # 🚀 Master GenAI: LangChain & LangGraph Tutorial
  
  **Your Comprehensive, Hands-On Curriculum for Mastering Production-Grade GenAI Systems**
  
  [![Python Edition](https://img.shields.io/badge/Python-3.10+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
  [![LangChain](https://img.shields.io/badge/LangChain-Latest-green.svg?style=for-the-badge&logo=chainlink&logoColor=white)](https://python.langchain.com/)
  [![LangGraph](https://img.shields.io/badge/LangGraph-Latest-orange.svg?style=for-the-badge&logo=graphql&logoColor=white)](https://langchain-ai.github.io/langgraph/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

  *From foundations to multi-agent architectures, become a world-class AI Engineer.*

</div>

<br/>

> 💡 **Welcome!** This is a production-grade, comprehensive tutorial designed to transform you from a beginner into a skilled GenAI engineer capable of building sophisticated AI systems using LangChain and LangGraph.

---

## 📑 Table of Contents
- [🎯 Why This Tutorial?](#-why-this-tutorial)
- [🧠 Learning Objectives](#-learning-objectives)
- [📖 Curriculum Structure](#-curriculum-structure)
- [🛠️ Prerequisites](#-prerequisites)
- [📦 Quick Start Installation](#-quick-start-installation)
- [🏗️ Hands-On Projects](#-hands-on-projects)
- [📈 Learning Path](#-learning-path)
- [🤝 Contributing](#-contributing)

---

## 🎯 Why This Tutorial?

Unlike standard documentation or quick-start guides, this curriculum provides:
- ✅ **Conceptual Depth**: Understand not just *how*, but *why* and *when*.
- ✅ **Real-World Focus**: Architecture patterns for production, not toy examples.
- ✅ **Engineering Rigor**: Best practices, scaling, observability, and system design.
- ✅ **Complete Coverage**: From single prompts to multi-agent orchestrated systems.
- ✅ **Interview Ready**: Curated practice questions and system design scenarios.

---

## 🧠 Learning Objectives

By the end of this journey, you will:
- **Master LangChain**: Leverage Chains, Prompts, Agents, Tools, and the powerful LCEL (Runnable) interface.
- **Master LangGraph**: Construct resilient State Machines, graph-based agents, and handle multi-agent orchestration.
- **Build Advanced RAG**: Implement production-grade Retrieval-Augmented Generation systems with vector DBs.
- **Ship to Production**: Gain practical skills in evaluation (LangSmith), monitoring, and latency optimization.

---

## 📖 Curriculum Structure

### 🌱 Phase 1: Foundations
*Build a rock-solid foundation in GenAI concepts and LangChain basics.*
| Chapter | Topic |
|---------|-------|
| [**01: GenAI Foundations**](./01_GenAI_Foundations.md) | LLMs, transformers, tokens, embeddings. |
| [**02: LLM Concepts**](./02_LLM_Concepts.md) | Temperature, top-p, fine-tuning vs RAG. |
| [**03: LangChain Introduction**](./03_LangChain_Introduction.md) | Architecture, philosophy, LCEL. |
| [**04: LangChain Core Modules**](./04_LangChain_Core_Modules.md) | Components, model I/O, retrieval. |
| [**05: Prompts and Chains**](./05_Prompts_and_Chains.md) | Prompt engineering, templates. |

### 🔧 Phase 2: LangChain Mastery
*Deep dive into LangChain's powerful features for building AI applications.*
| Chapter | Topic |
|---------|-------|
| [**06: Retrieval Augmented Generation**](./06_Retrieval_Augmented_Generation.md) | RAG architecture, document processing. |
| [**07: Tools and Function Calling**](./07_Tools_and_Function_Calling.md) | Tool creation, structured outputs. |
| [**08: LangChain Agents**](./08_LangChain_Agents.md) | Agent types, ReAct, planning. |

### 🕸️ Phase 3: LangGraph Excellence
*Master graph-based agent systems and state management.*
| Chapter | Topic |
|---------|-------|
| [**09: LangGraph Fundamentals**](./09_LangGraph_Fundamentals.md) | State graphs, nodes, edges, routing. |
| [**10: LangGraph Agent Systems**](./10_LangGraph_Agent_Systems.md) | Workflows, tool integration, interruption. |
| [**11: Multi-Agent Systems**](./11_Multi_Agent_Systems.md) | Orchestration, communication, collaboration. |
| [**12: Memory & State Management**](./12_Memory_and_State_Management.md) | Persistence, checkpoints, conversation memory. |

### 🏗️ Phase 4: Advanced & Production Topics
*Build scalable, performant systems with advanced patterns.*
| Chapter | Topic |
|---------|-------|
| [**13: Vector Databases**](./13_Vector_Databases.md) | Pinecone, Chroma, FAISS, optimization. |
| [**14: Building Production RAG**](./14_Production_RAG_Systems.md) | Hybrid search, reranking. |
| [**15-17: Production & Evaluation**](./15-17_Production_Evaluation_Debugging.md) | LangSmith, metrics, scaling, caching. |

### 🚀 Phase 5: Applied Mastery
*Apply your knowledge directly to real-world scenarios.*
| Chapter | Topic |
|---------|-------|
| [**18: Real-World Projects**](./18_Projects.md) | Complete project implementations. |
| [**19: System Design**](./19_System_Design.md) | Architecture patterns, design interviews. |
| [**20: Interview Prep**](./20_Interview_Questions.md) | Conceptual, coding, and system design Q&A. |

---

## 🛠️ Prerequisites

<details>
<summary><b>Click to expand System Requirements & Skills</b></summary>
<br/>

**Required Knowledge:**
- Intermediate Python programming 🐍
- Basic understanding of APIs, HTTP, and JSON
- Command line basics

**System Requirements:**
- Python 3.10+
- 8GB+ RAM recommended
- OpenAI API key (or equivalent LLM provider)
- VS Code (Recommended)
</details>

---

## 📦 Quick Start Installation

\\\ash
# 1. Clone the repository
git clone <repository-url>
cd GenAI-LangChain-LangGraph-Tutorial

# 2. Create and activate a Virtual Environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install core dependencies
pip install -U pip
pip install langchain langchain-openai langchain-community langgraph python-dotenv
\\\

---

## 🏗️ Hands-On Projects

This tutorial includes **real-world projects** designed to cement your knowledge:

1. 📄 **AI Document Chatbot**: RAG-based conversations over your private data.
2. 🔬 **AI Research Assistant**: Autonomous agent with web search & citation generation.
3. 💻 **Autonomous Coding Agent**: Iterative code generation, execution, and debugging.
4. 🤖 **Multi-Agent Research System**: LangGraph-coordinated specialized agents.
5. 📊 **AI Data Analyst**: SQL generation and insight extraction from raw databases.

---

## 📈 Learning Path

\\\mermaid
graph TD;
    A[Week 1-2: Foundations] --> B[Week 3-4: LangChain Core];
    B --> C[Week 5-6: LangGraph Mastery];
    C --> D[Week 7-8: Production Engineering];
    D --> E[Week 9-10: Mastery & Interviews];
    E --> F((World-Class GenAI Engineer));
\\\

---

## 🤝 Contributing

We welcome contributions! Found an error? Have a suggestion?
1. Open an issue describing the problem.
2. Submit a pull request with improvements.
3. Give us a ⭐️ if you find this tutorial helpful!

---

<div align="center">
  
  **Ready to build the future?** 
  
  **[Start with Chapter 1: GenAI Foundations →](./01_GenAI_Foundations.md)**
  
  <br/>
  
  *Made with ❤️ for the AI engineering community*

</div>
