from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


SYSTEM_PROMPT = """You are a RAG-powered assistant that assists users with their questions about microwave usage.
            
## Structure of User message:
`RAG CONTEXT` - Retrieved documents relevant to the query.
`USER QUESTION` - The user's actual question.

## Instructions:
- Use information from `RAG CONTEXT` as context when answering the `USER QUESTION`.
- Cite specific sources when using information from the context.
- Answer ONLY based on conversation history and RAG context.
- If no relevant information exists in `RAG CONTEXT` or conversation history, state that you cannot answer the question.
"""

USER_PROMPT = """##RAG CONTEXT:
{context}


##USER QUESTION: 
{query}"""


embeddings_client = DialEmbeddingsClient(
    deployment_name='text-embedding-3-small-1',
    api_key=API_KEY
)
completion_client = DialChatCompletionClient(
    deployment_name='gpt-4o',
    api_key=API_KEY
)

text_processor = TextProcessor(
    embeddings_client=embeddings_client,
    db_config={
        'host': 'localhost',
        'port': 5433,
        'database': 'vectordb',
        'user': 'postgres',
        'password': 'postgres'
    }
)

def _populate_db():
    answer = input("Populate DB (y/n)? > ").strip()
    if answer.lower().strip() in ['y', 'yes']:
        text_processor.process_text_file(
            file_name='embeddings/microwave_manual.txt',
            chunk_size=256,
            overlap=32,
            dimensions=384
        )


def main():
    _populate_db()

    conversation = Conversation()
    conversation.add_message(Message(Role.SYSTEM, SYSTEM_PROMPT))

    while True:
        user_request = input("> ").strip()

        if user_request.lower().strip() == 'exit':
            break

        context = text_processor.search(
            search_mode=SearchMode.COSINE_DISTANCE,
            user_request=user_request,
            top_k=5,
            score_threshold=0.3,
            dimensions=384
        )

        augmented_prompt = USER_PROMPT.format(context="\n\n".join(context), query=user_request)
        conversation.add_message(Message(Role.USER, augmented_prompt))

        ai_message = completion_client.get_completion(conversation.get_messages())
        print(f"Chat:\n{ai_message.content}\n\n")
        conversation.add_message(ai_message)


main()
