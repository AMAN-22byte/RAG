"""
TRUE RAG IMPLEMENTATION FOR CSV DATA
This demonstrates how to implement Retrieval-Augmented Generation for CSV files.
"""

from haystack import Pipeline, Document
from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack.components.builders import PromptBuilder
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack.components.generators import HuggingFaceLocalGenerator
from haystack.components.writers import DocumentWriter
from QASystem.utility import pinecone_config
from QASystem.data_loader import load_josaa_data
import pandas as pd

# RAG prompt template for CSV data
RAG_PROMPT = """You are a helpful college admission assistant. Use the provided JOSAA admission data to answer questions about colleges, AIR ranks, categories, and branches.

Context information from JOSAA database:
{% for doc in documents %}
{{ doc.content }}
{% endfor %}

Based on the above admission data, answer the following question. If the data doesn't contain the specific information, say so clearly.

Question: {{query}}

Answer:"""

def convert_csv_to_documents(max_docs=1000):
    """
    Convert JOSAA CSV data to Haystack documents for RAG.
    Each row becomes a document that can be retrieved and used for generation.
    """
    documents = []
    josaa_data = load_josaa_data()

    print(f"Converting CSV data to documents (max {max_docs})...")

    count = 0
    for round_name, df in josaa_data.items():
        for _, row in df.iterrows():
            if count >= max_docs:
                break

            # Create a comprehensive text document from each admission record
            doc_content = f"""
            College Admission Record:
            - Institution: {row['Institute']}
            - Program: {row['Academic Program Name']}
            - Category: {row.get('Seat Type', 'N/A')}
            - Quota: {row.get('Quota', 'N/A')}
            - Gender: {row.get('Gender', 'N/A')}
            - Opening Rank: {row['Opening Rank']}
            - Closing Rank: {row['Closing Rank']}
            - Admission Round: {round_name}
            - Year: {row['Year']}

            This record shows that students with AIR between {row['Opening Rank']} and {row['Closing Rank']}
            could get admission to {row['Academic Program Name']} at {row['Institute']}
            in the {row.get('Seat Type', 'general')} category during {round_name} of {row['Year']}.
            """.strip()

            # Create Haystack Document
            doc = Document(
                content=doc_content,
                meta={
                    "institute": row['Institute'],
                    "program": row['Academic Program Name'],
                    "category": row.get('Seat Type', ''),
                    "opening_rank": row['Opening Rank'],
                    "closing_rank": row['Closing Rank'],
                    "round": round_name,
                    "year": row['Year']
                }
            )

            documents.append(doc)
            count += 1

        if count >= max_docs:
            break

    print(f"Created {len(documents)} documents from CSV data")
    return documents

def ingest_csv_for_rag():
    """Ingest CSV documents into Pinecone for RAG retrieval"""
    print("Setting up RAG ingestion pipeline...")

    # Get documents
    documents = convert_csv_to_documents(max_docs=2000)  # Limit for demo

    # Create ingestion pipeline
    pipeline = Pipeline()
    pipeline.add_component("embedder", SentenceTransformersTextEmbedder())
    pipeline.add_component("writer", DocumentWriter(document_store=pinecone_config()))

    pipeline.connect("embedder", "writer")

    print("Ingesting documents into Pinecone...")
    pipeline.run({"embedder": {"documents": documents}})
    print("RAG ingestion complete!")

def create_rag_pipeline():
    """Create the RAG pipeline for question answering"""
    pipeline = Pipeline()

    # Add components
    pipeline.add_component("text_embedder", SentenceTransformersTextEmbedder())
    pipeline.add_component("retriever", PineconeEmbeddingRetriever(
        document_store=pinecone_config(),
        top_k=5  # Retrieve top 5 most relevant documents
    ))
    pipeline.add_component("prompt_builder", PromptBuilder(template=RAG_PROMPT))
    pipeline.add_component("llm", HuggingFaceLocalGenerator(
        model="gpt2",
        generation_kwargs={
            "max_new_tokens": 300,
            "temperature": 0.7,
            "do_sample": True,
            "pad_token_id": 50256
        }
    ))

    # Connect components
    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "prompt_builder.documents")
    pipeline.connect("prompt_builder", "llm")

    return pipeline

def ask_rag_question(query):
    """
    Ask a question using true RAG - retrieve relevant CSV data and generate answer.
    """
    try:
        pipeline = create_rag_pipeline()

        print(f"Processing RAG query: '{query}'")

        # Run the RAG pipeline
        results = pipeline.run({
            "text_embedder": {"text": query},
            "prompt_builder": {"query": query},
        })

        answer = results['llm']['replies'][0]
        retrieved_docs = results['retriever']['documents']

        print(f"Retrieved {len(retrieved_docs)} relevant documents")

        return {
            "query": query,
            "answer": answer,
            "method": "rag",
            "retrieved_docs_count": len(retrieved_docs),
            "sample_doc": retrieved_docs[0].content[:200] + "..." if retrieved_docs else None
        }

    except Exception as e:
        return {"error": f"RAG failed: {str(e)}", "method": "rag"}

if __name__ == "__main__":
    print("=== TRUE RAG FOR CSV DATA DEMO ===\n")

    # Step 1: Ingest CSV data for RAG (run this once)
    print("Step 1: Ingesting CSV data for RAG...")
    ingest_csv_for_rag()  # Run ingestion

    # Step 2: Ask questions using RAG
    print("\nStep 2: Asking questions with RAG...")

    test_questions = [
        "What colleges can I get with AIR 500 in computer science?",
        "Tell me about IIT Delhi admissions"
    ]

    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        result = ask_rag_question(question)

        if "error" in result:
            print(f"❌ Error: {result['error']}")
        else:
            print(f"✅ Answer: {result['answer']}")
            print(f"📄 Retrieved {result['retrieved_docs_count']} documents")
            if result['sample_doc']:
                print(f"📋 Sample retrieved content: {result['sample_doc']}")

    print("\n" + "="*60)
    print("🎉 TRUE RAG FOR CSV DATA COMPLETE!")
    print("\nKey differences from filtering:")
    print("✅ Retrieves relevant text chunks from CSV data")
    print("✅ Generates natural language answers")
    print("✅ Can answer complex questions about patterns/trends")
    print("✅ Not limited to exact database matches")