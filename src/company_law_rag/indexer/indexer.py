"""Azure AI Search indexer."""

from typing import List, Dict, Optional
import logging
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SimpleField,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AzureSearchIndexer:
    """Index documents to Azure AI Search."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        index_name: str,
        embedding_dimensions: int = 1536
    ):
        """Initialize the AzureSearchIndexer.
        
        Args:
            endpoint: Azure Search service endpoint
            api_key: Azure Search API key
            index_name: Name of the search index
            embedding_dimensions: Dimension of embedding vectors (default: 1536 for OpenAI)
        """
        self.endpoint = endpoint
        self.api_key = api_key
        self.index_name = index_name
        self.embedding_dimensions = embedding_dimensions
        
        # Initialize clients
        self.credential = AzureKeyCredential(api_key)
        self.index_client = SearchIndexClient(
            endpoint=endpoint,
            credential=self.credential
        )
        self.search_client = SearchClient(
            endpoint=endpoint,
            index_name=index_name,
            credential=self.credential
        )

    def create_index(self, include_vector_search: bool = True, recreate: bool = False) -> None:
        """Create the search index.
        
        Args:
            include_vector_search: Whether to include vector search configuration
            recreate: If True, delete existing index before creating
        """
        # Delete existing index if recreate is True
        if recreate:
            try:
                self.index_client.delete_index(self.index_name)
                logger.info(f"Deleted existing index '{self.index_name}'")
            except Exception as e:
                logger.info(f"No existing index to delete or error deleting: {e}")
        
        fields = [
            SimpleField(
                name="id",
                type=SearchFieldDataType.String,
                key=True,
                filterable=True,
            ),
            SearchableField(
                name="content",
                type=SearchFieldDataType.String,
                searchable=True,
            ),
            SimpleField(
                name="source",
                type=SearchFieldDataType.String,
                filterable=True,
                facetable=True,
            ),
            SimpleField(
                name="file_path",
                type=SearchFieldDataType.String,
                filterable=True,
            ),
            SimpleField(
                name="chunk_index",
                type=SearchFieldDataType.Int32,
                filterable=True,
                sortable=True,
            ),
            SimpleField(
                name="chunk_size",
                type=SearchFieldDataType.Int32,
                filterable=True,
                sortable=True,
            ),
        ]
        
        # Add vector field if embeddings are included
        if include_vector_search:
            fields.append(
                SearchField(
                    name="embedding",
                    type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                    searchable=True,
                    vector_search_dimensions=self.embedding_dimensions,
                    vector_search_profile_name="myHnswProfile",
                )
            )
            
            # Configure vector search
            vector_search = VectorSearch(
                algorithms=[
                    HnswAlgorithmConfiguration(
                        name="myHnsw",
                        parameters={
                            "m": 4,
                            "efConstruction": 400,
                            "efSearch": 500,
                            "metric": "cosine"
                        }
                    )
                ],
                profiles=[
                    VectorSearchProfile(
                        name="myHnswProfile",
                        algorithm_configuration_name="myHnsw",
                    )
                ],
            )
            
            index = SearchIndex(
                name=self.index_name,
                fields=fields,
                vector_search=vector_search
            )
        else:
            index = SearchIndex(name=self.index_name, fields=fields)
        
        try:
            result = self.index_client.create_or_update_index(index)
            logger.info(f"Index '{result.name}' created or updated successfully")
        except Exception as e:
            logger.error(f"Failed to create index: {e}")
            raise

    def index_documents(self, chunks: List[Dict]) -> None:
        """Index documents to Azure Search.
        
        Args:
            chunks: List of chunk dictionaries to index
        """
        if not chunks:
            logger.warning("No chunks to index")
            return
        
        try:
            # Upload documents in batches
            batch_size = 100
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                result = self.search_client.upload_documents(documents=batch)
                
                succeeded = sum(1 for r in result if r.succeeded)
                failed = len(result) - succeeded
                
                logger.info(
                    f"Batch {i//batch_size + 1}: "
                    f"{succeeded} documents indexed successfully, {failed} failed"
                )
            
            logger.info(f"Total documents indexed: {len(chunks)}")
            
        except Exception as e:
            logger.error(f"Failed to index documents: {e}")
            raise

    def delete_index(self) -> None:
        """Delete the search index."""
        try:
            self.index_client.delete_index(self.index_name)
            logger.info(f"Index '{self.index_name}' deleted successfully")
        except Exception as e:
            logger.error(f"Failed to delete index: {e}")
            raise

    def search(
        self,
        query: str,
        top: int = 5,
        vector: Optional[List[float]] = None
    ) -> List[Dict]:
        """Search the index.
        
        Args:
            query: Search query text
            top: Number of results to return
            vector: Optional query vector for hybrid search
            
        Returns:
            List of search results
        """
        try:
            if vector:
                # Hybrid search (text + vector)
                results = self.search_client.search(
                    search_text=query,
                    vector_queries=[{
                        "vector": vector,
                        "k_nearest_neighbors": top,
                        "fields": "embedding"
                    }],
                    top=top
                )
            else:
                # Text-only search
                results = self.search_client.search(
                    search_text=query,
                    top=top
                )
            
            return [dict(result) for result in results]
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise
