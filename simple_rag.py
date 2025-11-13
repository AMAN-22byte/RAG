"""
SIMPLE RAG SYSTEM: Template-based responses instead of complex generation
Avoids GPT-2 issues by providing structured insights from retrieved data.
"""

from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from QASystem.utility import pinecone_config

def get_simple_rag_result(query):
    """
    Simplified RAG: Retrieve relevant data and provide template-based insights.
    Much faster and more reliable than GPT-2 generation.
    """
    try:
        # Create retrieval-only pipeline (no generation)
        embedder = SentenceTransformersTextEmbedder()
        retriever = PineconeEmbeddingRetriever(document_store=pinecone_config(), top_k=5)

        # Warm up the embedder
        embedder.warm_up()

        # Get query embedding and retrieve documents
        query_embedding = embedder.run(text=query)["embedding"]
        retrieved_docs = retriever.run(query_embedding=query_embedding)["documents"]

        if not retrieved_docs or len(retrieved_docs) == 0:
            return {
                "answer": "I couldn't find specific admission data matching your query in the knowledge base. Try:\n\n• Using specific AIR numbers (e.g., 'CS NIT OBC AIR 1000')\n• Checking if your AIR is realistic for target colleges\n• Exploring different branches or categories\n• Asking about general admission patterns",
                "method": "simple_rag",
                "message": "No relevant admission data found."
            }

        # Analyze retrieved documents and extract key information
        colleges_mentioned = set()
        categories_found = set()
        branches_found = set()
        air_ranges = []
        rounds_found = set()
        years_found = set()

        for doc in retrieved_docs:
            content = doc.content

            # Extract college names
            if "College:" in content:
                college_line = [line for line in content.split('\n') if line.startswith("College:")]
                if college_line:
                    college = college_line[0].replace("College:", "").strip()
                    if college and college != "N/A":
                        colleges_mentioned.add(college)

            # Extract categories
            if "Category:" in content:
                category_line = [line for line in content.split('\n') if line.startswith("Category:")]
                if category_line:
                    category = category_line[0].replace("Category:", "").strip()
                    if category and category != "N/A":
                        categories_found.add(category)

            # Extract branches/programs
            if "Program:" in content:
                program_line = [line for line in content.split('\n') if line.startswith("Program:")]
                if program_line:
                    program = program_line[0].replace("Program:", "").strip()
                    # Extract branch keywords
                    program_lower = program.lower()
                    if "computer science" in program_lower or "cse" in program_lower:
                        branches_found.add("Computer Science")
                    if "mechanical" in program_lower or "mech" in program_lower:
                        branches_found.add("Mechanical")
                    if "electrical" in program_lower or "ee" in program_lower:
                        branches_found.add("Electrical")
                    if "civil" in program_lower or "ce" in program_lower:
                        branches_found.add("Civil")
                    if "chemical" in program_lower or "ch" in program_lower:
                        branches_found.add("Chemical")

            # Extract AIR ranges
            if "Opening Rank:" in content and "Closing Rank:" in content:
                try:
                    opening_part = content.split("Opening Rank:")[1].split()[0]
                    closing_part = content.split("Closing Rank:")[1].split()[0]
                    if opening_part.isdigit() and closing_part.isdigit():
                        air_ranges.extend([int(opening_part), int(closing_part)])
                except:
                    pass

            # Extract rounds and years
            if "Round:" in content:
                round_line = [line for line in content.split('\n') if line.startswith("Round:")]
                if round_line:
                    round_val = round_line[0].replace("Round:", "").strip()
                    if round_val and round_val != "N/A":
                        rounds_found.add(round_val)

            if "Year:" in content:
                year_line = [line for line in content.split('\n') if line.startswith("Year:")]
                if year_line:
                    year_val = year_line[0].replace("Year:", "").strip()
                    if year_val and year_val != "N/A":
                        years_found.add(year_val)

        # Create intelligent response based on extracted data
        response_parts = []
        response_parts.append("📊 Based on JOSAA admission data analysis:")

        if colleges_mentioned:
            colleges_list = list(colleges_mentioned)[:5]  # Limit to 5 colleges
            response_parts.append(f"\n🏫 Relevant Colleges Found: {', '.join(colleges_list)}")

        if branches_found:
            response_parts.append(f"\n🎓 Branches Available: {', '.join(branches_found)}")

        if categories_found:
            response_parts.append(f"\n📋 Categories in Data: {', '.join(categories_found)}")

        if air_ranges:
            min_air = min(air_ranges)
            max_air = max(air_ranges)
            avg_air = sum(air_ranges) // len(air_ranges)
            response_parts.append(f"\n🎯 AIR Ranges Found: {min_air:,} - {max_air:,} (avg: {avg_air:,})")

        if rounds_found:
            response_parts.append(f"\n🔄 Admission Rounds: {', '.join(sorted(rounds_found))}")

        if years_found:
            response_parts.append(f"\n📅 Data from Years: {', '.join(sorted(years_found))}")

        # Add helpful advice based on query type and results
        response_parts.append("\n💡 Recommendations:")

        if not colleges_mentioned and not branches_found and not categories_found:
            # No specific data found - provide general college admission advice
            response_parts.append("• Your AIR may be too low for top colleges, or the specific college/branch combination isn't in our dataset")
            response_parts.append("• Consider exploring different categories (OBC/SC/ST/EWS) for better chances")
            response_parts.append("• Look into newer IITs and NITs which may have lower cutoffs")
            response_parts.append("• Consider state-level engineering colleges as alternatives")
            response_parts.append("• Some private universities accept JEE Main scores with lower AIRs")
        elif "air" in query.lower() and air_ranges:
            response_parts.append("• Compare your AIR with the ranges shown above")
            response_parts.append("• Consider different categories if your AIR is borderline")
        else:
            response_parts.append("• Use specific AIR numbers for precise college recommendations")
            response_parts.append("• Try queries like: 'CS NIT OBC AIR 1000'")

        if branches_found:
            response_parts.append("• The branches shown above are available in the retrieved data")
        else:
            response_parts.append("• Explore different branches if your preferred one is competitive")

        response_parts.append("• Check multiple admission rounds (Round 1-6) for better options")
        response_parts.append("• Consider geographical preferences and campus facilities")

        final_answer = "\n".join(response_parts)

        return {
            "answer": final_answer,
            "method": "simple_rag",
            "retrieved_docs": len(retrieved_docs),
            "colleges_found": len(colleges_mentioned),
            "categories_found": list(categories_found),
            "branches_found": list(branches_found),
            "air_range": f"{min(air_ranges)}-{max(air_ranges)}" if air_ranges else None
        }

    except Exception as e:
        return {
            "answer": f"I encountered an issue analyzing the admission data: {str(e)}. \n\n💡 Try using specific queries like:\n• 'Computer science NIT OBC AIR 1000'\n• 'Civil engineering IITs for AIR 500'\n• 'SC category colleges'",
            "method": "simple_rag",
            "error": str(e)
        }