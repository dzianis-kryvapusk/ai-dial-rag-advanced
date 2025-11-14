from enum import StrEnum

import psycopg2
from psycopg2.extras import RealDictCursor

from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: DialEmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    def process_text_file(self, file_name: str, chunk_size: int, overlap: int, dimensions: int,
                          truncate_table: bool = True):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0:
            raise ValueError("overlap can not be negative")
        if overlap >= chunk_size:
            raise ValueError("overlap should be lower than chunk_size")

        chunks = self._get_chunks(file_name, chunk_size, overlap)
        print(f"Processing {len(chunks)} chunks from {file_name}")

        embeddings = self.embeddings_client.get_embeddings(chunks, dimensions)

        with self._get_connection() as conn:
            if truncate_table:
                self._truncate_table(conn)

            for i in range(len(chunks)):
                self._save_chunk(conn, embeddings.get(i), chunks[i], file_name)
        print(f"{file_name} is processed")

    def _get_chunks(self, file_name, chunk_size, overlap):
        with open(file_name, 'r', encoding='utf-8') as file:
            content = file.read()

        return chunk_text(content, chunk_size, overlap)

    def _truncate_table(self, conn):
        with conn.cursor() as cur:
            print("Truncating the table")
            cur.execute("TRUNCATE TABLE vectors")
            conn.commit()

    def _save_chunk(self, conn, embedding: list[float], chunk: str, document_name: str):
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO vectors (document_name, text, embedding) VALUES (%s, %s, %s::vector)",
                (document_name, chunk, f"[{','.join(map(str, embedding))}]")
            )
            conn.commit()

    def search(self, search_mode: SearchMode, user_request: str, top_k: int,
               score_threshold: float, dimensions: int) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")

        query_embedding = self.embeddings_client.get_embeddings(inputs=user_request, dimensions=dimensions)[0]
        vector_string = f"[{','.join(map(str, query_embedding))}]"

        max_distance = self._convert_score_to_distance(search_mode, score_threshold)
        retrieved_chunks = []
        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(self._get_search_query(search_mode), (vector_string, vector_string, max_distance, top_k))
                results = cur.fetchall()

                print(f"Found {len(results)} chunks:")
                for i, row in enumerate(results):
                    print(f"{i} - Distance: {row['distance']:.2f}\n{row['text']}")
                    retrieved_chunks.append(row['text'])

        return retrieved_chunks

    def _convert_score_to_distance(self, search_mode: SearchMode, score_threshold: float):
        if search_mode == SearchMode.EUCLIDIAN_DISTANCE:
            return float('inf') if score_threshold <= 0 else (1.0 / score_threshold) - 1.0
        if search_mode == SearchMode.COSINE_DISTANCE:
            return 1.0 - score_threshold
        raise ValueError("Search mode is unknown")

    def _get_search_query(self, search_mode: SearchMode) -> str:
        return """SELECT text, embedding {search_mode} %s::vector AS distance
                  FROM vectors
                  WHERE embedding {search_mode} %s::vector <= %s
                  ORDER BY distance
                  LIMIT %s""".format(search_mode='<->' if search_mode == SearchMode.EUCLIDIAN_DISTANCE else '<=>')
