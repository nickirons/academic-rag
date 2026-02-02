# Academic RAG - AI Super-Tutor

A Streamlit-based RAG (Retrieval-Augmented Generation) application that serves as an AI-powered tutor for academic content.

## Features

- **Document Upload**: Upload course materials (PDFs) organized by week/topic
- **Conversational AI**: Chat with an AI tutor that references your course materials
- **Concept Extraction**: Automatically extracts key concepts from uploaded content
- **Syllabus Management**: Organize materials by course weeks/topics

## Tech Stack

- **Frontend**: Streamlit
- **LLM**: OpenAI GPT
- **Embeddings**: OpenAI Embeddings
- **Vector Store**: FAISS
- **Framework**: LangChain

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/nickirons/academic-rag.git
   cd academic-rag
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install streamlit langchain langchain-openai langchain-community faiss-cpu python-dotenv PyPDF2
   ```

4. Create a `.env` file with your OpenAI API key:
   ```
   OPENAI_API_KEY=your_api_key_here
   ```

5. Add your course materials to the `data/` folder and run the database creation:
   ```bash
   python create_database.py
   ```

6. Start the application:
   ```bash
   streamlit run app.py
   ```

## Project Structure

```
academic-rag/
├── app.py              # Main Streamlit application
├── rag_engine.py       # RAG chain and retrieval logic
├── concept_manager.py  # Concept extraction utilities
├── create_database.py  # Vector database creation script
├── course_map.json     # Course structure configuration
├── data/               # Course materials (PDFs)
└── vectorstore/        # FAISS vector database (generated)
```

## Usage

1. Use the sidebar to add new course weeks and upload relevant PDFs
2. Ask questions in the chat interface
3. The AI tutor will respond using context from your uploaded materials
