# RAG Chatbot Refactored with Gradio Interface - Deployment Version

import os
from dotenv import load_dotenv

import gradio as gr
from typing import List, Tuple, Optional

from langchain_community.document_loaders import (
    WebBaseLoader, PyPDFDirectoryLoader, CSVLoader)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.schema import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain_core.runnables import RunnableParallel
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient


class RAGChatbot:
    """
    A reusable RAG (Retrieval-Augmented Generation) chatbot class.

    This class encapsulates all RAG functionality including document loading,
    text splitting, vector store creation, and question answering.
    """

    def __init__(self,
                 chunk_size: int = 500,
                 chunk_overlap: int = 0,
                 retriever_k: int = 5,
                 temperature: float = 0):
        """
        Initialize the RAG chatbot.

        Args:
            chunk_size: Size of text chunks for splitting
            chunk_overlap: Overlap between chunks
            retriever_k: Number of documents to retrieve
            temperature: LLM temperature setting
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retriever_k = retriever_k
        self.temperature = temperature

        # Initialize components
        self._setup_environment()
        self._setup_models()
        self._setup_prompt_template()

        # These will be set during document loading
        self.vectorstore = None
        self.retriever = None
        self.rag_chain_with_source = None

    def _setup_environment(self):
        """Set up environment variables."""
        os.environ["ALLOW_RESET"] = "TRUE"
        # First try loading from .env file, then rely on environment variables
        try:
            load_dotenv('.env', override=True)
        except:
            pass  # If .env doesn't exist, rely on environment variables

    def _setup_models(self):
        """Initialize the embedding model and LLM."""
        self.embedding_model = AzureOpenAIEmbeddings(
            model=os.getenv('AZURE_OPENAI_EMBEDDING_DEPLOYMENT'),
            azure_endpoint=os.getenv('AZURE_OPENAI_EMBEDDING_ENDPOINT'),
            api_version=os.getenv('AZURE_OPENAI_EMBEDDING_API_VERSION'),
            api_key=os.getenv('AZURE_OPENAI_EMBEDDING_API_KEY')
        )

        self.llm = AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            temperature=self.temperature,
            max_tokens=None,
            timeout=None,
            max_retries=2,
        )

    def _setup_prompt_template(self):
        """Set up the custom prompt template."""
        template = """
        Use only the following pieces of context to answer the question at the end.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Be as detailed as possible with your responses.
        Always say "Thanks for asking!" at the end of the answer.

        {context}

        Question: {question}
        Helpful Answer:"""

        self.custom_rag_prompt = PromptTemplate.from_template(template)

    def load_documents(self,
                      web_urls: Optional[List[str]] = None,
                      pdf_directory: Optional[str] = None,
                      csv_files: Optional[List[dict]] = None):
        """
        Load documents from various sources.

        Args:
            web_urls: List of URLs to load
            pdf_directory: Directory containing PDF files
            csv_files: List of CSV file configurations
        """
        documents = []

        # Load web documents
        if web_urls:
            for url in web_urls:
                web_loader = WebBaseLoader(url)
                documents.extend(web_loader.load())

        # Load PDF documents from directory
        if pdf_directory:
            pdf_dir_loader = PyPDFDirectoryLoader(pdf_directory)
            documents.extend(pdf_dir_loader.load())

        # Load CSV documents
        if csv_files:
            for csv_config in csv_files:
                csv_loader = CSVLoader(**csv_config)
                documents.extend(csv_loader.load())

        return documents

    def _split_documents(self, documents):
        """Split documents into chunks."""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        return text_splitter.split_documents(documents)

    def _create_vector_store(self, splits):
        """Create vector store from document splits."""

        qdrant_url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")
        coll = os.getenv("QDRANT_COLLECTION", "rag_chatbot")

        if not qdrant_url or not api_key:
            raise ValueError("Qdrant URL and API key must be set in environment variables.")

        client = QdrantClient(url=qdrant_url, api_key=api_key)
        try:
            client.get_collection(coll)
        except Exception as e:
            if "Not found" in str(e):
                # Collection does not exist, we will create it
                print(f"🔄 Collection '{coll}' does not exist. Creating new collection...")

        try:
            # Try existing collection
            self.vectorstore = QdrantVectorStore.from_existing_collection(
                collection_name=coll,
                embedding=self.embedding_model,
                url=qdrant_url,
                api_key=api_key
            )
            print("✅ Loaded existing Qdrant collection:", coll)
        except Exception:
            # Create new collection from docs
            self.vectorstore = QdrantVectorStore.from_documents(
                documents=splits,
                embedding=self.embedding_model,
                url=qdrant_url,
                api_key=api_key,
                collection_name=coll
            )
            print("🔁 Created & uploaded new Qdrant collection:", coll)

        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": self.retriever_k}
        )

    def _setup_rag_chain(self):
        """Set up the RAG chain for question answering."""
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        rag_chain_from_docs = (
            RunnablePassthrough.assign(context=(lambda x: format_docs(x["context"])))
            | self.custom_rag_prompt
            | self.llm
            | StrOutputParser()
        )

        self.rag_chain_with_source = RunnableParallel(
            {"context": self.retriever, "question": RunnablePassthrough()}
        ).assign(answer=rag_chain_from_docs)

    def initialize_with_default_data(self):
        """Initialize with the default data sources from the original code."""
        # Default data sources
        web_urls = ["https://en.wikipedia.org/wiki/2025_Singaporean_general_election"]

        # Use environment variable for data directory if set, otherwise use default
        data_dir = os.getenv("DATA_DIRECTORY", "data")
        pdf_directory = data_dir

        # Check if the directory exists
        if not os.path.exists(pdf_directory):
            print(f"Warning: PDF directory {pdf_directory} does not exist. Creating it...")
            os.makedirs(pdf_directory, exist_ok=True)

        # Set up CSV file paths using the data directory
        csv_files = []

        # First CSV: aiml-learning-resources.csv
        csv_file_path = os.path.join(data_dir, "aiml-learning-resources.csv")
        if os.path.exists(csv_file_path):
            csv_files.append({
                "file_path": csv_file_path,
                "csv_args": {
                    "delimiter": ",",
                    "quotechar": '"',
                    "fieldnames": ["Title", "Resource type", "Learning area", "Description", "Link"],
                },
                "source_column": "Title",
            })
        else:
            print(f"Warning: CSV file {csv_file_path} not found.")

        # Load and process documents
        documents = self.load_documents(web_urls, pdf_directory, csv_files)
        splits = self._split_documents(documents)
        self._create_vector_store(splits)
        self._setup_rag_chain()

    def ask_question(self, question: str) -> Tuple[str, str]:
        """
        Process a user question and return answer with sources.

        Args:
            question: The user's question

        Returns:
            Tuple of (answer, sources_text)
        """
        if not self.rag_chain_with_source:
            return "Chatbot not initialized. Please load documents first.", ""

        if not question.strip():
            return "Please enter a question.", ""

        try:
            # Get completion with citation
            completion = self.rag_chain_with_source.invoke(question)

            # Format the answer
            answer = completion['answer']

            # Format sources
            sources_text = "**Sources:**\n\n"
            docs = completion['context']
            for i, doc in enumerate(docs, 1):
                sources_text += f"**Document #{i}:**\n"
                sources_text += f"- Source metadata: {doc.metadata}\n"
                sources_text += f"- Content snippet: {doc.page_content[:200]}...\n\n"

            return answer, sources_text

        except Exception as e:
            return f"Error: {str(e)}", ""

    def create_gradio_interface(self):
        """Create and return a Gradio interface for the chatbot."""
        with gr.Blocks(title="RAG Chatbot") as app:
            gr.Markdown("# RAG Chatbot")
            gr.Markdown("Ask questions about the loaded documents!")

            with gr.Row():
                with gr.Column():
                    question_input = gr.Textbox(
                        label="Enter your question:",
                        placeholder="Type your question here...",
                        lines=2
                    )
                    submit_btn = gr.Button("Ask Question", variant="primary")

            with gr.Row():
                with gr.Column():
                    answer_output = gr.Textbox(
                        label="Answer:",
                        lines=8,
                        max_lines=20
                    )
                with gr.Column():
                    sources_output = gr.Textbox(
                        label="Sources:",
                        lines=8,
                        max_lines=20
                    )

            # Set up the interaction
            submit_btn.click(
                fn=self.ask_question,
                inputs=[question_input],
                outputs=[answer_output, sources_output]
            )

            # Also allow Enter key to submit
            question_input.submit(
                fn=self.ask_question,
                inputs=[question_input],
                outputs=[answer_output, sources_output]
            )

        return app


def main():
    """Main function to run the chatbot with default configuration."""
    # Create chatbot instance
    chatbot = RAGChatbot()

    # Initialize with default data
    chatbot.initialize_with_default_data()

    # Create and launch Gradio interface
    app = chatbot.create_gradio_interface()

    # Configure for deployment - use environment variables or default values
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))

    app.launch(
        server_name=server_name,
        server_port=server_port,
        share=False,  # Don't use share in production
        debug=False   # Disable debug in production
    )


if __name__ == "__main__":
    main()
