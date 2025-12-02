"""Markdown file reader."""

from pathlib import Path
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MarkdownReader:
    """Read markdown files from a directory."""

    def __init__(self, directory_path: str):
        """Initialize the MarkdownReader.
        
        Args:
            directory_path: Path to directory containing markdown files
        """
        self.directory_path = Path(directory_path)
        if not self.directory_path.exists():
            raise ValueError(f"Directory not found: {directory_path}")

    def read_file(self, file_path: Path) -> Dict[str, str]:
        """Read a single markdown file.
        
        Args:
            file_path: Path to markdown file
            
        Returns:
            Dictionary with file metadata and content
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            return {
                'file_name': file_path.name,
                'file_path': str(file_path),
                'content': content,
                'size': len(content)
            }
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {e}")
            raise

    def read_all_files(self) -> List[Dict[str, str]]:
        """Read all markdown files from the directory.
        
        Returns:
            List of dictionaries containing file metadata and content
        """
        markdown_files = []
        
        # Find all .md files recursively
        for md_file in self.directory_path.rglob("*.md"):
            try:
                doc = self.read_file(md_file)
                markdown_files.append(doc)
                logger.info(f"Read file: {md_file.name} ({doc['size']} chars)")
            except Exception as e:
                logger.error(f"Failed to read {md_file}: {e}")
                continue
        
        logger.info(f"Total files read: {len(markdown_files)}")
        return markdown_files
