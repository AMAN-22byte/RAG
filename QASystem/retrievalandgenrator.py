from haystack.utils import Secret
from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack.components.builders import PromptBuilder
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack.components.generators import HuggingFaceLocalGenerator
from haystack import Pipeline
from QASystem.ingestion import ingest
from QASystem.utility import pinecone_config
from QASystem.data_loader import get_colleges_for_air, predict_round_for_college, load_josaa_data
import os
import re
import pandas as pd
from dotenv import load_dotenv

# RAG prompt for CSV data
rag_prompt_template = """You are a helpful college admission assistant. Use the provided JOSAA admission data to answer questions about colleges, AIR ranks, categories, and branches.

Context information from JOSAA database:
{% for doc in documents %}
{{ doc.content }}
{% endfor %}

Based on the above admission data, answer the following question. If the data doesn't contain the specific information, say so clearly.

Question: {{query}}

Answer:"""

def csv_to_documents():
    """
    Convert JOSAA CSV data to text documents for RAG.
    Each row becomes a document describing admission data.
    """
    documents = []
    josaa_data = load_josaa_data()

    for round_name, df in josaa_data.items():
        for _, row in df.iterrows():
            # Create a readable text document from each row
            doc_text = f"""
            College: {row['Institute']}
            Program: {row['Academic Program Name']}
            Category: {row.get('Seat Type', 'N/A')}
            Quota: {row.get('Quota', 'N/A')}
            Gender: {row.get('Gender', 'N/A')}
            Opening Rank: {row['Opening Rank']}
            Closing Rank: {row['Closing Rank']}
            Round: {round_name}
            Year: {row['Year']}
            """.strip()

            documents.append({
                "content": doc_text,
                "meta": {
                    "institute": row['Institute'],
                    "program": row['Academic Program Name'],
                    "category": row.get('Seat Type', ''),
                    "opening_rank": row['Opening Rank'],
                    "closing_rank": row['Closing Rank'],
                    "round": round_name,
                    "year": row['Year']
                }
            })

    return documents

def get_rag_result(query):
    """
    True RAG implementation: Retrieve relevant admission data and generate natural language response.
    """
    try:
        # Create RAG pipeline
        rag_pipeline = Pipeline()

        # Add components
        rag_pipeline.add_component("text_embedder", SentenceTransformersTextEmbedder())
        rag_pipeline.add_component("retriever", PineconeEmbeddingRetriever(document_store=pinecone_config(), top_k=10))
        rag_pipeline.add_component("prompt_builder", PromptBuilder(template=rag_prompt_template))
        rag_pipeline.add_component("llm", HuggingFaceLocalGenerator(model="gpt2", generation_kwargs={"max_new_tokens": 200, "temperature": 0.7, "do_sample": True, "pad_token_id": 50256}))

        # Connect components
        rag_pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
        rag_pipeline.connect("retriever.documents", "prompt_builder.documents")
        rag_pipeline.connect("prompt_builder", "llm")

        # Run RAG pipeline
        results = rag_pipeline.run({
            "text_embedder": {"text": query},
            "prompt_builder": {"query": query},
        })

        answer = results['llm']['replies'][0]
        return {"answer": answer, "method": "rag"}

    except Exception as e:
        return {"error": f"RAG failed: {str(e)}", "method": "rag"}

def get_result(query):
    # Check for JOSAA specific queries
    air_match = re.search(r'air\s+(\d+)', query, re.IGNORECASE)
    college_keywords = ['iit', 'nit', 'iiit', 'indian institute of technology', 'college', 'institute']
    has_college_keyword = any(keyword in query.lower() for keyword in college_keywords)

    # JOSAA Query Detection: Must have college keyword + (AIR or round or category or branch)
    has_admission_terms = ("round" in query.lower() or "category" in query.lower() or
                          "branch" in query.lower() or "engineering" in query.lower() or
                          "science" in query.lower() or "technology" in query.lower())
    is_josaa_query = has_college_keyword and (air_match or has_admission_terms)

    if is_josaa_query:
        # Handle college queries (with or without AIR)
        if has_college_keyword:
            # Use provided AIR or default to a reasonable value for demonstration
            air = int(air_match.group(1)) if air_match else 10000  # Default high AIR for "what's available"
            query_lower = query.lower()

            # Extract filters with sequential processing to avoid conflicts
            filters = {}
            working_query = query_lower

            # Step 1: Extract specific college names first (remove them from query)
            college_mappings = {
                'iit delhi': 'iit delhi',
                'iit bombay': 'iit bombay',
                'iit madras': 'iit madras',
                'iit kanpur': 'iit kanpur',
                'iit kharagpur': 'iit kharagpur',
                'iit roorkee': 'iit roorkee',
                'nit trichy': 'nit trichy',
                'nit warangal': 'nit warangal',
                'iiit hyderabad': 'iiit hyderabad'
            }

            for college_phrase, college_name in college_mappings.items():
                if college_phrase in working_query:
                    filters['college'] = college_name
                    working_query = working_query.replace(college_phrase, ' ')
                    break

            # Step 2: Extract category (remove from query)
            category_mappings = {
                'open': ['open', 'general'],
                'obc': ['obc', 'obc-ncl'],
                'sc': ['sc', 'scheduled caste'],
                'st': ['st', 'scheduled tribe'],
                'ews': ['ews', 'economically weaker']
            }

            for cat_name, cat_keywords in category_mappings.items():
                for keyword in cat_keywords:
                    if keyword in working_query:
                        filters['category'] = cat_name
                        working_query = working_query.replace(keyword, ' ')
                        break
                if filters.get('category'):
                    break

            # Step 3: Extract branch (remove from query) - prioritize longer matches first
            branch_mappings = [
                ('computer science', ['computer science']),
                ('information technology', ['information technology']),
                ('biotechnology', ['biotechnology', 'bio tech']),
                ('mechanical', ['mechanical', 'mech']),
                ('electrical', ['electrical']),
                ('electronics', ['electronics', 'ece']),
                ('civil', ['civil']),
                ('chemical', ['chemical', 'ch']),
                ('aerospace', ['aerospace', 'ae']),
                ('mining', ['mining', 'mn']),
                ('computer science', ['cse']),  # cse after computer science to avoid conflicts
                ('electrical', ['ee']),  # ee after electrical
                ('civil', ['ce']),  # ce after civil
                ('chemical', ['ch']),  # ch after chemical
                ('computer science', ['cs'])  # cs last to avoid conflicts
            ]

            for branch_name, branch_keywords in branch_mappings:
                for keyword in branch_keywords:
                    if f' {keyword} ' in working_query or working_query.startswith(f'{keyword} ') or working_query.endswith(f' {keyword}'):
                        filters['branch'] = branch_name
                        working_query = working_query.replace(keyword, ' ')
                        break
                if filters.get('branch'):
                    break

            # Step 4: Extract college type (only if no specific college)
            if not filters.get('college'):
                if 'iiit' in working_query:
                    filters['college_type'] = 'iiit'
                elif 'nit' in working_query:
                    filters['college_type'] = 'nit'
                elif 'iit' in working_query:
                    filters['college_type'] = 'iit'

            colleges = get_colleges_for_air(air, **filters)
            if colleges:
                # Return exactly 20 colleges in JSON format
                limited_colleges = colleges[:20]
                college_list = []
                for col in limited_colleges:
                    college_list.append({
                        "institute": col['institute'],
                        "program": col['program'],
                        "seat_type": col['seat_type'],
                        "round": col['round'],
                        "year": col['year']
                    })

                # Build filter summary
                filter_summary = []
                if filters.get('college_type'):
                    filter_summary.append(f"Type: {filters['college_type'].upper()}")
                if filters.get('category'):
                    filter_summary.append(f"Category: {filters['category'].upper()}")
                if filters.get('branch'):
                    filter_summary.append(f"Branch: {filters['branch'].title()}")
                if filters.get('college'):
                    filter_summary.append(f"College: {filters['college']}")

                filter_text = " | ".join(filter_summary) if filter_summary else "All Colleges"

                return {
                    "air": air,
                    "filters_applied": filter_text,
                    "total_available": len(colleges),
                    "colleges": college_list
                }
            else:
                filter_desc = []
                if filters.get('college_type'):
                    filter_desc.append(filters['college_type'].upper())
                if filters.get('category'):
                    filter_desc.append(filters['category'].upper())
                if filters.get('branch'):
                    filter_desc.append(filters['branch'].title())
                if filters.get('college'):
                    filter_desc.append(filters['college'])

                filter_text = " ".join(filter_desc) if filter_desc else ""
                return {"error": f"No colleges found for AIR {air} with filters: {filter_text}"}

        # Handle college round prediction queries
        elif "round" in query.lower() and has_college_keyword:
            college_name_match = re.search(r'(?:iit|nit|iiit|indian institute of technology|college)\s+([a-zA-Z\s]+?)(?:\s+in\s+round|\s+round|\s+with|$)', query, re.IGNORECASE)
            if college_name_match:
                college_name = college_name_match.group(1).strip()
                air_match_in_college = re.search(r'air\s+(\d+)', query, re.IGNORECASE)
                if air_match_in_college:
                    air = int(air_match_in_college.group(1))
                    round_pred = predict_round_for_college(college_name, air)
                else:
                    round_pred = predict_round_for_college(college_name)
                return {
                    "college": college_name,
                    "air": air if air_match_in_college else None,
                    "prediction": round_pred
                }
            else:
                return {"error": "Please specify a college name for round prediction"}

    # Only handle college admission queries - reject all others
    return {"error": "This system only handles college admission queries. Please ask about colleges, AIR ranks, or admission rounds."}

if __name__ == '__main__':
    #loading the environment variable
    '''load_dotenv()
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    os.environ['PINECONE_API_KEY'] = PINECONE_API_KEY
    
    print("Import Successfully")'''
    
    result=get_result("what is rag?")
    print(result)
