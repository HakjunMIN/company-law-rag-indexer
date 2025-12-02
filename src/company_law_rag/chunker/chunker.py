"""Semantic text chunker using LangChain."""

from typing import List, Dict
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SemanticChunker:
    """Chunk text semantically using LangChain text splitters."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        azure_endpoint: str = None,
        azure_api_key: str = None,
        azure_deployment: str = None,
        api_version: str = "2023-05-15"
    ):
        """Initialize the SemanticChunker.
        
        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Number of characters to overlap between chunks
            azure_endpoint: Azure OpenAI endpoint (optional)
            azure_api_key: Azure OpenAI API key (optional)
            azure_deployment: Azure OpenAI deployment name (optional)
            api_version: Azure OpenAI API version (default: 2023-05-15)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize text splitter with markdown ### heading separator
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n### ", "\n## ", "\n# ", "\n\n", "\n", " ", ""]
        )
        
        # Initialize embeddings if Azure OpenAI credentials provided
        self.embeddings = None
        if azure_endpoint and azure_api_key and azure_deployment:
            self.embeddings = AzureOpenAIEmbeddings(
                azure_endpoint=azure_endpoint,
                api_key=azure_api_key,
                azure_deployment=azure_deployment,
                api_version=api_version
            )

    def chunk_document(self, document: Dict[str, str]) -> List[Dict[str, any]]:
        """Chunk a single document.
        
        Args:
            document: Document dictionary with 'content', 'file_name', and 'file_path'
            
        Returns:
            List of chunk dictionaries
        """
        content = document['content']
        file_name = document['file_name']
        file_path = document['file_path']
        
        # Create LangChain Document
        doc = Document(
            page_content=content,
            metadata={
                'source': file_name,
                'file_path': file_path
            }
        )
        
        # Split document
        chunks = self.text_splitter.split_documents([doc])
        
        # Convert to dictionary format
        chunk_dicts = []
        for idx, chunk in enumerate(chunks):
            # Create safe ID by replacing invalid characters
            safe_file_name = file_name.replace('.', '_').replace(' ', '_')
            chunk_dict = {
                'id': f"{safe_file_name}_{idx}",
                'content': chunk.page_content,
                'source': file_name,
                'file_path': file_path,
                'chunk_index': idx,
                'chunk_size': len(chunk.page_content)
            }
            
            # Add embedding if available
            if self.embeddings:
                try:
                    embedding = self.embeddings.embed_query(chunk.page_content)
                    chunk_dict['embedding'] = embedding
                except Exception as e:
                    logger.warning(f"Failed to generate embedding for chunk {idx}: {e}")
            
            chunk_dicts.append(chunk_dict)
        
        logger.info(f"Created {len(chunk_dicts)} chunks from {file_name}")
        return chunk_dicts

    def chunk_documents(self, documents: List[Dict[str, str]]) -> List[Dict[str, any]]:
        """Chunk multiple documents.
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        
        for doc in documents:
            try:
                chunks = self.chunk_document(doc)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"Failed to chunk document {doc.get('file_name', 'unknown')}: {e}")
                continue
        
        logger.info(f"Total chunks created: {len(all_chunks)}")
        return all_chunks
