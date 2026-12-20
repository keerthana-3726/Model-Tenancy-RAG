# Rental Rights Advisor 🏠
### A Generative AI & RAG-Based Chatbot for Understanding Rental Rights

## 📌 Project Overview

Rental Rights Advisor is a Generative AI-powered chatbot designed to help tenants, landlords, and other users understand rental-related provisions in the **Model Tenancy Act, 2021**.

Legal documents can be lengthy and difficult to understand, especially for people unfamiliar with legal terminology. Finding specific information about security deposits, rental agreements, maintenance responsibilities, or eviction can take time.

This project addresses that challenge by allowing users to ask rental-related questions in simple, everyday language and receive easy-to-understand answers based on the Act, along with relevant source passages for reference.

The project was developed as part of a **10-day Generative AI training program conducted by Innomatics Research Labs at Malla Reddy University**, in collaboration with my teammates.

## 🎯 Objectives

- Make rental-related information easier to understand and access.
- Allow users to ask questions using natural language.
- Retrieve relevant information from the Model Tenancy Act, 2021.
- Generate answers grounded in retrieved document content.
- Provide source references to help users verify the information.

## ✨ Features

- **Natural Language Question Answering:** Ask rental-related questions in everyday language.
- **Document-Based Responses:** Generate answers using relevant content from the Model Tenancy Act, 2021.
- **Hybrid Retrieval:** Combine semantic search and keyword-based retrieval to find relevant passages.
- **Reranking:** Refine retrieved results to prioritize relevant information.
- **Source References:** Display supporting document passages along with generated answers.
- **Interactive Web Interface:** Simple and user-friendly interface built using Streamlit.
- **Retrieval Pipeline Visibility:** View relevant retrieval information and understand how the system finds context for answering questions.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Docling | PDF document extraction and processing |
| LangChain | Integration of retrieval and language model components |
| LangChain Text Splitters | Splitting documents into smaller chunks |
| Sentence Transformers | Dense text embeddings |
| FastEmbed | Efficient embedding support |
| BM25 | Keyword-based information retrieval |
| Qdrant | Vector storage and retrieval |
| Transformers | NLP and model support |
| Google Gemini | Natural-language answer generation |
| python-dotenv | Loading environment variables |
| Hybrid RAG | Combining retrieval methods to improve relevant context |

## 🏗️ System Workflow

1. Load the Model Tenancy Act, 2021 document.
2. Extract text from the PDF using Docling.
3. Split the extracted text into smaller chunks for retrieval.
4. Generate dense embeddings and prepare keyword-based retrieval.
5. Store and retrieve document information using Qdrant.
6. Retrieve relevant passages using hybrid search.
7. Refine the retrieved results using reranking and selection techniques.
8. Pass the user's question and relevant context to Google Gemini.
9. Generate a simple, context-based answer.
10. Display the answer and supporting source passages in the Streamlit application.

## 📂 Project Structure

```text
Rag Project/
│
├── myenv/                  # Python virtual environment (not uploaded)
├── tenancy_qdrant/         # Pre-built Qdrant database
├── .env                    # Gemini API key (not uploaded)
├── .gitignore              # Files excluded from Git tracking
├── app.py                  # Main Streamlit application
├── README.md               # Project documentation
└── requirements.txt        # Python dependencies
```

## ⚙️ Setup and Installation

### Prerequisites

- Python 3.12 recommended
- pip package installer
- Git
- Google Gemini API key

### 1. Clone the Repository

Clone the project from GitHub:

```bash
git clone https://github.com/keerthana-3726/Model-Tenancy-RAG.git
```

### 2. Navigate to the Project Directory

```bash
cd Model-Tenancy-RAG
```

### 3. Create a Virtual Environment

```bash
python -m venv myenv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
myenv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the API Key

Create a `.env` file in the project directory and add your Google Gemini API key:

```env
GOOGLE_API_KEY=your_api_key_here
```

Keep your API key private. Never upload your `.env` file to GitHub.

### 7. Make Sure the Qdrant Database Is Available

The application uses a pre-built Qdrant database named `tenancy_qdrant`, which contains the indexed document information required for retrieval.

Make sure the `tenancy_qdrant` folder is available in the project directory and contains the required database files before running the application.

### 8. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 💡 Example Questions

- What are the rules regarding security deposits?
- What responsibilities does a landlord have for property maintenance?
- What should a rental agreement contain?
- What provisions are available regarding eviction?
- What are the responsibilities of tenants under the Act?

## 📚 Knowledge Base

The chatbot uses the **Model Tenancy Act, 2021**, published by the Ministry of Housing and Urban Affairs, Government of India.

The responses are based on the document used in the project's knowledge base.

**Important Note:** The Model Tenancy Act is a model framework, and its adoption and implementation can vary across states and Union Territories. This chatbot provides document-based general information for educational purposes and should not be treated as formal legal advice.

## 🚀 Future Improvements

- Expand the knowledge base to include applicable state-specific rental laws.
- Improve retrieval accuracy and answer evaluation.
- Add conversation history and follow-up question support.
- Improve the user interface and accessibility.
- Add more reliable document citations and section-level references.

## 👩‍💻 Project Development

Developed as a team project during the 10-day Generative AI training program by Innomatics Research Labs.

This project provided practical learning in document processing, Retrieval-Augmented Generation (RAG), hybrid information retrieval, prompt engineering, and deploying AI applications.



