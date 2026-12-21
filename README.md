# RAG Document Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to upload PDF and TXT documents and ask questions about their content. The application retrieves relevant information from the uploaded documents and uses the Groq LLM to generate answers based on the retrieved context.

## Features

- **Document Upload:** Upload multiple PDF and TXT documents.
- **Text Extraction:** Extract text from PDF pages and TXT files.
- **Text Chunking:** Split extracted text into smaller, overlapping chunks.
- **Text Embeddings:** Generate embeddings using Sentence Transformers.
- **Vector Search:** Store and retrieve relevant document chunks using FAISS.
- **AI-Powered Answers:** Generate answers using the Groq API.
- **Source References:** Display the source document and page number used to generate answers.
- **Conversation History:** Maintain context for follow-up questions.
- **Answer Quality Evaluation:** Evaluate how strongly generated answers are supported by retrieved document content.
- **Sample Documents:** Try the chatbot using preloaded sample documents.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Streamlit | Web application interface |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector similarity search |
| Groq API | LLM-based answer generation |
| NumPy | Numerical operations |
| PyPDF | PDF text extraction |

## How It Works

The application follows a Retrieval-Augmented Generation pipeline:

1. **Document Upload:** Users upload PDF or TXT documents.
2. **Text Extraction:** The application extracts text from the uploaded documents.
3. **Text Chunking:** Extracted text is divided into smaller overlapping chunks.
4. **Embedding Generation:** Sentence Transformers converts each chunk into a numerical vector representation.
5. **Vector Indexing:** FAISS stores the embeddings for efficient similarity search.
6. **Question Retrieval:** When a user asks a question, the application converts it into an embedding and retrieves the most relevant document chunks.
7. **Answer Generation:** The retrieved chunks are passed as context to the Groq LLM, which generates an answer based on the document content.
8. **Answer Evaluation:** The application evaluates how strongly the generated answer is supported by the retrieved context.

## Project Structure

```text
RAG-Document-Chatbot/
│
├── .streamlit/
│   └── config.toml
│
├── sample_docs/
│   ├── Sample_Document_1.pdf
│   └── Sample_Document_2.pdf
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The sample document filenames above are illustrative.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd RAG-Document-Chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Groq API Key

Create a file named `secrets.toml` inside the `.streamlit` folder.

Add your API key:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

Get your API key from:

https://console.groq.com/keys

**Important:** Never upload `secrets.toml` or your actual API key to GitHub.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## Usage

1. Launch the application.
2. Upload one or more PDF or TXT documents using the sidebar.
3. Click **Process uploaded files**.
4. Wait for the documents to be processed and indexed.
5. Enter your question in the chat interface.
6. View the generated answer along with its source references.
7. Check the Answer Quality section for retrieval similarity and groundedness evaluation.

You can also select **Use sample documents** to try the application without uploading your own documents.

## Configuration

The application provides advanced settings to customize the RAG pipeline:

| Parameter | Default Value |
|---|---:|
| Embedding Model | all-MiniLM-L6-v2 |
| Chunk Size | 900 characters |
| Chunk Overlap | 150 characters |
| Retrieved Chunks (Top-K) | 4 |
| Maximum File Size | 25 MB |
| LLM Provider | Groq |

These settings can be adjusted through the application's sidebar.

## Limitations

- Supports PDF and TXT files only.
- Scanned or image-only PDFs are not supported because OCR is not implemented.
- Answers depend on the information available in the uploaded documents.
- Groundedness scores are AI-generated estimates of document support, not guarantees of factual correctness.

## Security

The Groq API key is stored using Streamlit Secrets or an environment variable. API credentials and sensitive configuration files are excluded from version control.

## Author

**Angajala Dinesh Kartheek**

B.Tech – Computer Science and Engineering

Indian Institute of Technology Bhubaneswar