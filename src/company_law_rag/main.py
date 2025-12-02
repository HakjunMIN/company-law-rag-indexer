"""Main pipeline script for Company Law RAG."""

import os
import logging
from dotenv import load_dotenv

from company_law_rag.markdown_reader import MarkdownReader
from company_law_rag.chunker import SemanticChunker
from company_law_rag.indexer import AzureSearchIndexer

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Run the RAG pipeline."""
    
    # Configuration from environment variables
    MARKDOWN_DIR = os.getenv('MARKDOWN_DIR', 'data/markdown')
    AZURE_SEARCH_ENDPOINT = os.getenv('AZURE_SEARCH_ENDPOINT')
    AZURE_SEARCH_KEY = os.getenv('AZURE_SEARCH_KEY')
    AZURE_SEARCH_INDEX = os.getenv('AZURE_SEARCH_INDEX', 'company-law-index')
    AZURE_OPENAI_ENDPOINT = os.getenv('AZURE_OPENAI_ENDPOINT')
    AZURE_OPENAI_API_KEY = os.getenv('AZURE_OPENAI_API_KEY')
    AZURE_OPENAI_DEPLOYMENT = os.getenv('AZURE_OPENAI_DEPLOYMENT')
    AZURE_OPENAI_API_VERSION = os.getenv('AZURE_OPENAI_API_VERSION', '2023-05-15')
    CHUNK_SIZE = int(os.getenv('CHUNK_SIZE', '1000'))
    CHUNK_OVERLAP = int(os.getenv('CHUNK_OVERLAP', '200'))
    
    # Validate required environment variables
    if not AZURE_SEARCH_ENDPOINT:
        raise ValueError("AZURE_SEARCH_ENDPOINT environment variable is required")
    if not AZURE_SEARCH_KEY:
        raise ValueError("AZURE_SEARCH_KEY environment variable is required")
    
    logger.info("Starting Company Law RAG Pipeline")
    logger.info(f"Markdown directory: {MARKDOWN_DIR}")
    logger.info(f"Azure Search endpoint: {AZURE_SEARCH_ENDPOINT}")
    logger.info(f"Index name: {AZURE_SEARCH_INDEX}")
    
    # Step 1: Read markdown files
    logger.info("\n=== Step 1: Reading Markdown Files ===")
    reader = MarkdownReader(MARKDOWN_DIR)
    documents = reader.read_all_files()
    
    if not documents:
        logger.warning("No markdown files found. Exiting.")
        return
    
    logger.info(f"Successfully read {len(documents)} documents")
    
    # Step 2: Chunk documents
    logger.info("\n=== Step 2: Chunking Documents ===")
    chunker = SemanticChunker(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        azure_api_key=AZURE_OPENAI_API_KEY,
        azure_deployment=AZURE_OPENAI_DEPLOYMENT,
        api_version=AZURE_OPENAI_API_VERSION
    )
    chunks = chunker.chunk_documents(documents)
    
    if not chunks:
        logger.warning("No chunks created. Exiting.")
        return
    
    logger.info(f"Successfully created {len(chunks)} chunks")
    
    # Step 3: Index to Azure AI Search
    logger.info("\n=== Step 3: Indexing to Azure AI Search ===")
    
    # Detect embedding dimensions from chunks
    embedding_dimensions = 1536  # default
    if chunks and 'embedding' in chunks[0]:
        embedding_dimensions = len(chunks[0]['embedding'])
        logger.info(f"Detected embedding dimensions: {embedding_dimensions}")
    
    indexer = AzureSearchIndexer(
        endpoint=AZURE_SEARCH_ENDPOINT,
        api_key=AZURE_SEARCH_KEY,
        index_name=AZURE_SEARCH_INDEX,
        embedding_dimensions=embedding_dimensions
    )
    
    # Create or update index
    logger.info("Creating/updating search index...")
    include_vectors = AZURE_OPENAI_ENDPOINT is not None and any('embedding' in chunk for chunk in chunks)
    
    # Try to create index, recreate if dimensions changed
    try:
        indexer.create_index(include_vector_search=include_vectors)
    except Exception as e:
        if "cannot be changed" in str(e).lower():
            logger.warning("Index schema changed, recreating index...")
            indexer.create_index(include_vector_search=include_vectors, recreate=True)
        else:
            raise
    
    # Index documents
    logger.info("Indexing documents...")
    indexer.index_documents(chunks)
    
    logger.info("\n=== Pipeline Completed Successfully ===")
    logger.info(f"Total documents processed: {len(documents)}")
    logger.info(f"Total chunks indexed: {len(chunks)}")
    logger.info(f"Index name: {AZURE_SEARCH_INDEX}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        raise
