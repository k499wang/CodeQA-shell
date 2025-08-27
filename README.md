# CodeQA Shell

CodeQA Shell is a command-line interface tool designed to interact with your codebase using a Retrieval-Augmented Generation (RAG) system. It leverages OpenAI for embeddings and language model capabilities, and Pinecone for efficient vector storage and retrieval. This tool helps you quickly find relevant information within your project by semantically searching your code.

## Features

*   **Semantic Code Search:** Find code snippets based on natural language queries.
*   **RAG System:** Combines retrieval of relevant code with a language model for intelligent responses.
*   **Pinecone Integration:** Utilizes Pinecone for high-performance vector indexing and search.
*   **OpenAI Integration:** Uses OpenAI's embedding models for code representation and chat models for generating answers.
*   **Configurable:** Easily adjust settings like embedding model, chat model, chunk sizes, and Pinecone details.

## Getting Started

### Prerequisites

Before you begin, ensure you have the following installed:

*   Python 3.8+
*   `pip` (Python package installer)
*   An OpenAI API Key
*   A Pinecone API Key and an existing Pinecone index

### Installation

2.  **Create and activate a virtual environment:**

    ```bash
    python -m venv venv
    # On Windows
    .\venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

## Configuration

This project uses environment variables for sensitive information and configurable settings. Create a `.env` file in the root directory of the project based on the provided `.env.example`:

```bash
cp .env.example .env
```

Open the newly created `.env` file and fill in your API keys and Pinecone details:

```ini
# Required environment variables
OPENAI_API_KEY="your_openai_api_key_here"
PINECONE_API_KEY="your_pinecone_api_key_here"
PINECONE_INDEX="your_pinecone_index_name"

# Optional environment variables
PINECONE_CLOUD="aws" # or "gcp", "azure"
PINECONE_REGION="us-east-1" # e.g., "us-west-2", "eu-west-1"
```

## Usage

This section details how to use the CodeQA Shell CLI. Ensure your virtual environment is activated before running any commands.

### Interactive Chat REPL

For an interactive conversational experience with your codebase, you can start the chat REPL:

```bash
python -m src/cli.py chat
```

In this mode, you can continuously ask questions and receive answers based on your indexed codebase until you exit the REPL.


### General Commands

To see a list of available commands and their options:

```bash
python -m src/cli.py --help
```

### Indexing Your Project

Before you can query your codebase, you need to index it. This command processes your project files and stores their embeddings in Pinecone:

```bash
python -m src/cli.py index
```

### Querying Your Project

To ask questions about your codebase:

```bash
python -m src/cli.py query "How do I update user profiles?"
```
## Dependencies

Key dependencies used in this project include:

*   `openai`: For interacting with OpenAI's API.
*   `pinecone-client`: For managing and querying Pinecone indexes.
*   `typer`: For building the command-line interface.
*   `python-dotenv`: For loading environment variables.
*   `httpx`: A robust HTTP client.
*   `numpy`: For numerical operations, especially with embeddings.
*   `rich`: For rich text and beautiful formatting in the terminal.
*   `tqdm`: For progress bars.
*   `tiktoken`: For tokenizing text with OpenAI models.
*   `tree-sitter`: For parsing code.

