"""
HYBRID SYSTEM: Structured Filtering + RAG Fallback
Combines the best of both approaches for college admission queries.
"""

from simple_rag import get_simple_rag_result as get_rag_result
from QASystem.data_loader import get_colleges_for_air
import re

def try_groq_llm(college_name, query):
    """Try Groq models (fast and cost-effective)"""
    try:
        import groq
        import os
        from dotenv import load_dotenv

        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key or api_key == "your-groq-api-key-here":
            return None

        client = groq.Groq(api_key=api_key)

        # Different prompts for specific colleges vs general questions
        if college_name and college_name != "general_college_question":
            prompt = f"""You are a knowledgeable college admissions expert. Provide accurate, helpful information about the following Indian engineering college:

College: {college_name}
User Query: {query}

Please provide:
1. Brief overview of the college (establishment year, location, type)
2. Popular engineering programs offered
3. Notable rankings or achievements
4. Admission process (if known)
5. Campus facilities and notable features
6. Any special programs or research focus areas

Keep the response informative but concise. Format in a clear, readable way."""
        else:
            prompt = f"""You are a knowledgeable college admissions expert specializing in Indian engineering education. Answer the following question about colleges, admissions, or engineering education in India:

Question: {query}

Provide accurate, helpful information based on current knowledge of Indian engineering colleges (IITs, NITs, IIITs, etc.). Include relevant details about rankings, admissions, programs, and career prospects where applicable.

Keep the response informative, balanced, and focused on facts. Format in a clear, readable way."""

        response = client.chat.completions.create(
            model="mixtral-8x7b-32768",  # Fast and capable model
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000,
            temperature=0.7
        )

        answer = response.choices[0].message.content.strip()
        return {
            "answer": answer,
            "method": "llm_college_info" if college_name != "general_college_question" else "llm_general",
            "college": college_name if college_name != "general_college_question" else None,
            "source": "groq_mixtral"
        }
    except Exception as e:
        return None

def try_openai_llm(college_name, query):
    """Try OpenAI GPT models"""
    try:
        import openai
        import os
        from dotenv import load_dotenv

        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key or api_key == "your-openai-api-key-here":
            return None

        openai.api_key = api_key

        # Different prompts for specific colleges vs general questions
        if college_name and college_name != "general_college_question":
            prompt = f"""You are a knowledgeable college admissions expert. Provide accurate, helpful information about the following Indian engineering college:

College: {college_name}
User Query: {query}

Please provide:
1. Brief overview of the college (establishment year, location, type)
2. Popular engineering programs offered
3. Notable rankings or achievements
4. Admission process (if known)
5. Campus facilities and notable features
6. Any special programs or research focus areas

Keep the response informative but concise. Format in a clear, readable way."""
        else:
            prompt = f"""You are a knowledgeable college admissions expert specializing in Indian engineering education. Answer the following question about colleges, admissions, or engineering education in India:

Question: {query}

Provide accurate, helpful information based on current knowledge of Indian engineering colleges (IITs, NITs, IIITs, etc.). Include relevant details about rankings, admissions, programs, and career prospects where applicable.

Keep the response informative, balanced, and focused on facts. Format in a clear, readable way."""

        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000,
            temperature=0.7
        )

        answer = response.choices[0].message.content.strip()
        return {
            "answer": answer,
            "method": "llm_college_info" if college_name != "general_college_question" else "llm_general",
            "college": college_name if college_name != "general_college_question" else None,
            "source": "openai_gpt"
        }
    except Exception as e:
        return None

def try_anthropic_llm(college_name, query):
    """Try Anthropic Claude models"""
    try:
        import anthropic
        import os
        from dotenv import load_dotenv

        load_dotenv()
        api_key = os.getenv("ANTHROPIC_API_KEY")

        if not api_key or api_key == "your-anthropic-api-key-here":
            return None

        client = anthropic.Anthropic(api_key=api_key)

        prompt = f"""You are a knowledgeable college admissions expert. Provide accurate, helpful information about the following Indian engineering college:

College: {college_name}
User Query: {query}

Please provide:
1. Brief overview of the college (establishment year, location, type)
2. Popular engineering programs offered
3. Notable rankings or achievements
4. Admission process (if known)
5. Campus facilities and notable features
6. Any special programs or research focus areas

Keep the response informative but concise. Format in a clear, readable way."""

        response = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=800,
            temperature=0.7,
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response.content[0].text.strip()
        return {
            "answer": answer,
            "method": "llm_college_info" if college_name != "general_college_question" else "llm_general",
            "college": college_name if college_name != "general_college_question" else None,
            "source": "anthropic_claude"
        }
    except Exception as e:
        return None

def try_google_llm(college_name, query):
    """Try Google Gemini models"""
    try:
        import google.generativeai as genai
        import os
        from dotenv import load_dotenv

        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key or api_key == "your-google-api-key-here":
            return None

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-pro')

        prompt = f"""You are a knowledgeable college admissions expert. Provide accurate, helpful information about the following Indian engineering college:

College: {college_name}
User Query: {query}

Please provide:
1. Brief overview of the college (establishment year, location, type)
2. Popular engineering programs offered
3. Notable rankings or achievements
4. Admission process (if known)
5. Campus facilities and notable features
6. Any special programs or research focus areas

Keep the response informative but concise. Format in a clear, readable way."""

        response = model.generate_content(prompt)
        answer = response.text.strip()

        return {
            "answer": answer,
            "method": "llm_college_info" if college_name != "general_college_question" else "llm_general",
            "college": college_name if college_name != "general_college_question" else None,
            "source": "google_gemini"
        }
    except Exception as e:
        return None

def try_huggingface_llm(college_name, query):
    """Try HuggingFace Inference API"""
    try:
        import requests
        import os
        from dotenv import load_dotenv

        load_dotenv()
        api_key = os.getenv("HF_API_TOKEN")

        if not api_key or api_key == "your-huggingface-api-key-here":
            return None

        API_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.1"
        headers = {"Authorization": f"Bearer {api_key}"}

        # Different prompts for specific colleges vs general questions
        if college_name and college_name != "general_college_question":
            prompt = f"""You are a knowledgeable college admissions expert. Provide accurate, helpful information about the following Indian engineering college:

College: {college_name}
User Query: {query}

Please provide:
1. Brief overview of the college (establishment year, location, type)
2. Popular engineering programs offered
3. Notable rankings or achievements
4. Admission process (if known)
5. Campus facilities and notable features
6. Any special programs or research focus areas

Keep the response informative but concise. Format in a clear, readable way."""
        else:
            prompt = f"""You are a knowledgeable college admissions expert specializing in Indian engineering education. Answer the following question about colleges, admissions, or engineering education in India:

Question: {query}

Provide accurate, helpful information based on current knowledge of Indian engineering colleges (IITs, NITs, IIITs, etc.). Include relevant details about rankings, admissions, programs, and career prospects where applicable.

Keep the response informative, balanced, and focused on facts. Format in a clear, readable way."""

        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 800,
                "temperature": 0.7,
                "do_sample": True
            }
        }

        response = requests.post(API_URL, headers=headers, json=payload)
        response.raise_for_status()

        result = response.json()
        if isinstance(result, list) and result:
            answer = result[0].get('generated_text', '').strip()
            # Remove the original prompt from response
            if answer.startswith(prompt):
                answer = answer[len(prompt):].strip()
        else:
            answer = str(result)

        return {
            "answer": answer,
            "method": "llm_college_info",
            "college": college_name,
            "source": "huggingface_api"
        }
    except Exception as e:
        return None

def get_college_info_from_llm(college_name, query):
    """
    Enhanced college information retrieval with multiple fallback options.
    Tries OpenAI first, then falls back to local knowledge base.
    """
    # Try multiple LLM providers in order of preference
    providers = [
        ("groq", try_groq_llm),
        ("openai", try_openai_llm),
        ("anthropic", try_anthropic_llm),
        ("google", try_google_llm),
        ("huggingface", try_huggingface_llm),
    ]

    for provider_name, provider_func in providers:
        try:
            print(f"🔄 Trying {provider_name}...")
            result = provider_func(college_name, query)
            if result:
                print(f"✅ {provider_name} succeeded for '{college_name}'")
                return result
        except Exception as e:
            print(f"⚠️ {provider_name} failed: {str(e)}")
            continue

    # If all LLM providers fail, use knowledge base
    print(f"📚 All LLM providers failed, using knowledge base for '{college_name}'")

    # Fallback to local knowledge base
    print(f"📚 Using local knowledge base for '{college_name}'")
    return get_college_info_from_knowledge_base(college_name, query)

def get_college_info_from_knowledge_base(college_name, query):
    """
    Provide college information from a curated knowledge base.
    This serves as a reliable fallback when LLM APIs are unavailable.
    """
    # Normalize college name for matching
    college_lower = college_name.lower().strip()

    # College information database (expandable)
    college_db = {
        "iiitdm kurnool": {
            "name": "IIITDM Kurnool",
            "full_name": "Indian Institute of Information Technology, Design and Manufacturing",
            "location": "Kurnool, Andhra Pradesh",
            "established": 2015,
            "type": "IIIT (Institute of National Importance)",
            "programs": ["Computer Science", "Electronics & Communication", "Mechanical Engineering", "Design"],
            "rankings": "Among top emerging engineering institutes in India",
            "admission": "Through JEE Main, direct admission to B.Tech programs",
            "facilities": "Modern campus, research labs, design studios, sports facilities",
            "special": "Focus on Design and Manufacturing, industry collaborations"
        },
        "iit delhi": {
            "name": "IIT Delhi",
            "full_name": "Indian Institute of Technology Delhi",
            "location": "New Delhi, Delhi",
            "established": 1961,
            "type": "IIT (Institute of National Importance)",
            "programs": ["Computer Science", "Electrical", "Mechanical", "Civil", "Chemical", "Engineering Physics"],
            "rankings": "Consistently ranked #1-2 among IITs, NIRF ranking: 2 (2023)",
            "admission": "Through JEE Advanced, highly competitive",
            "facilities": "State-of-the-art labs, research centers, sports complex, hostels",
            "special": "Strong industry connections, excellent placement record"
        },
        "nit trichy": {
            "name": "NIT Trichy",
            "full_name": "National Institute of Technology Tiruchirappalli",
            "location": "Tiruchirappalli, Tamil Nadu",
            "established": 1964,
            "type": "NIT (Institute of National Importance)",
            "programs": ["Computer Science", "Electrical", "Mechanical", "Civil", "Chemical", "ECE"],
            "rankings": "NIRF ranking: 9 (2023), best NIT consistently",
            "admission": "Through JEE Main, high competition",
            "facilities": "Large campus, research facilities, sports, cultural centers",
            "special": "Strong alumni network, good placement record"
        },
        "iiit hyderabad": {
            "name": "IIIT Hyderabad",
            "full_name": "International Institute of Information Technology Hyderabad",
            "location": "Hyderabad, Telangana",
            "established": 1998,
            "type": "IIIT (Deemed University)",
            "programs": ["Computer Science", "Electronics", "Computational Linguistics", "Civil"],
            "rankings": "NIRF ranking: 48 (2023), excellent CS program",
            "admission": "Through JEE Main, UGEE (for some programs)",
            "facilities": "Modern campus, research labs, innovation center",
            "special": "Focus on research, strong industry partnerships"
        }
    }

    # Try exact match first
    if college_lower in college_db:
        info = college_db[college_lower]

        answer = f"""🏫 **{info['name']}**

📍 **Location**: {info['location']}
📅 **Established**: {info['established']}
🏛️ **Type**: {info['type']}

🎓 **Popular Programs**:
{chr(10).join(f"   • {program}" for program in info['programs'])}

🏆 **Rankings**: {info['rankings']}

📝 **Admission**: {info['admission']}

🏢 **Facilities**: {info['facilities']}

✨ **Special Features**: {info['special']}

💡 **Note**: This is general information. For specific admission details, check the official website or JOSAA portal."""

        return {
            "answer": answer,
            "method": "knowledge_base",
            "college": college_name,
            "source": "local_database"
        }

    # Try partial matching for common variations
    for key, info in college_db.items():
        if key.replace(" ", "").replace("-", "") in college_lower.replace(" ", "").replace("-", ""):
            return get_college_info_from_knowledge_base(key, query)

    # If no match found, provide general guidance
    answer = f"""I don't have specific information about "{college_name}" in my current knowledge base.

📚 **General Guidance for Indian Engineering Colleges**:

🏫 **Types of Institutions**:
   • **IITs**: Most prestigious, JEE Advanced required
   • **NITs**: National level, JEE Main required
   • **IIITs**: Focus on IT and design
   • **State Colleges**: Regional options
   • **Private Universities**: Various admission processes

🎯 **Admission Routes**:
   • **JEE Main + Advanced**: For IITs/NITs/IIITs
   • **State Entrance Exams**: For state colleges
   • **University Exams**: For private institutions
   • **Direct Admission**: Merit-based for some programs

💡 **Tips**:
   • Check NIRF rankings for quality assessment
   • Visit official websites for accurate information
   • Consider location, fees, and placement records
   • Look at accreditation and faculty quality

For specific college details, please check the official website or reliable education portals."""

    return {
        "answer": answer,
        "method": "general_guidance",
        "college": college_name,
        "source": "general_knowledge"
    }

def get_hybrid_result(query):
    """
    Enhanced hybrid system that intelligently chooses between:
    1. Structured filtering (for AIR-based queries)
    2. RAG fallback (when no results found from structured search)
    3. College information via LLM (for specific college queries)
    4. General RAG (for other college-related questions)
    """
    # Check if this is a college admission query
    college_keywords = ['iit', 'nit', 'iiit', 'indian institute of technology', 'college', 'institute', 'admission', 'rank', 'air']
    has_college_keyword = any(keyword in query.lower() for keyword in college_keywords)

    if not has_college_keyword:
        return {"error": "This system only handles college admission queries. Please ask about colleges, AIR ranks, or admission rounds."}

    # Check for specific college information queries (e.g., "tell me about IIITDM Kurnool")
    college_info_patterns = [
        r'tell me about (.+)',
        r'what is (.+)\??',
        r'information about (.+)',
        r'details about (.+)',
        r'about (.+)',
        r'explain (.+)',
        r'describe (.+)'
    ]

    college_name = None
    for pattern in college_info_patterns:
        match = re.search(pattern, query.lower())
        if match:
            potential_college = match.group(1).strip()
            # Check if it looks like a college name or contains college-related keywords
            college_indicators = ['iit', 'nit', 'iiit', 'college', 'institute', 'university', 'engineering', 'technology']
            if any(word in potential_college.lower() for word in college_indicators):
                college_name = potential_college.title()
                break

    # Also check for general college questions that should use LLM
    general_college_patterns = [
        r'best (.+) (colleges?|institutes?|iits?|nits?|iiits?)',
        r'top (.+) (colleges?|institutes?|iits?|nits?|iiits?)',
        r'good (.+) for (.+)',
        r'which (.+) (colleges?|institutes?|should i|can i)',
        r'what are (.+) (colleges?|institutes?)',
        r'compare (.+) (and|with|vs)',
        r'difference between (.+) and (.+)',
        r'(.+) vs (.+)',
        r'pros and cons of (.+)',
        r'advantages of (.+)',
        r'is (.+) good for',
        r'how to choose (.+)',
        r'factors to consider (.+)',
        r'(.+) engineering colleges',
        r'(.+) for engineering',
        r'engineering (.+) in india'
    ]

    is_general_college_question = False
    for pattern in general_college_patterns:
        if re.search(pattern, query.lower()):
            is_general_college_question = True
            break

    # Additional check for questions that start with "what", "which", "how", "best", "top"
    question_starters = ['what are', 'what is', 'which', 'how to', 'how do', 'best', 'top', 'good']
    if any(query.lower().startswith(starter) for starter in question_starters):
        # Additional check to ensure it's college-related
        college_words = ['college', 'institute', 'iit', 'nit', 'iiit', 'engineering', 'admission', 'jee', 'air']
        if any(word in query.lower() for word in college_words):
            is_general_college_question = True

    # If it's a specific college information query OR a general college question, use LLM
    if (college_name and len(college_name.split()) >= 1) or is_general_college_question:
        if college_name:
            print(f"🏫 College information query detected: {college_name}")
        else:
            print("🤖 General college question detected - using LLM")
        return get_college_info_from_llm(college_name or "general_college_question", query)

    # Check for AIR-based queries (use structured filtering first)
    air_match = re.search(r'air\s+(\d+)', query, re.IGNORECASE)

    if air_match:
        print("🔍 AIR query detected - trying structured filtering first...")

        # Extract filters from query
        air = int(air_match.group(1))
        query_lower = query.lower()
        filters = {}

        # College names
        college_mappings = {
            'iit delhi': 'iit delhi', 'iit bombay': 'iit bombay', 'iit madras': 'iit madras',
            'iit kanpur': 'iit kanpur', 'iit kharagpur': 'iit kharagpur', 'iit roorkee': 'iit roorkee',
            'nit trichy': 'nit trichy', 'nit warangal': 'nit warangal', 'iiit hyderabad': 'iiit hyderabad'
        }

        for college_phrase, college_name in college_mappings.items():
            if college_phrase in query_lower:
                filters['college'] = college_name
                query_lower = query_lower.replace(college_phrase, ' ')
                break

        # College type
        if not filters.get('college'):
            if 'iiit' in query_lower:
                filters['college_type'] = 'iiit'
            elif 'nit' in query_lower:
                filters['college_type'] = 'nit'
            elif 'iit' in query_lower:
                filters['college_type'] = 'iit'

        # Category
        category_mappings = {
            'open': ['open', 'general'], 'obc': ['obc', 'obc-ncl'],
            'sc': ['sc', 'scheduled caste'], 'st': ['st', 'scheduled tribe'],
            'ews': ['ews', 'economically weaker']
        }

        for cat_name, cat_keywords in category_mappings.items():
            for keyword in cat_keywords:
                if keyword in query_lower:
                    filters['category'] = cat_name
                    query_lower = query_lower.replace(keyword, ' ')
                    break
            if filters.get('category'):
                break

        # Branch
        branch_mappings = {
            'computer science': ['computer science', 'cse'], 'mechanical': ['mechanical', 'mech'],
            'electrical': ['electrical', 'ee'], 'civil': ['civil', 'ce'],
            'chemical': ['chemical', 'ch'], 'biotechnology': ['biotechnology', 'bio tech'],
            'electronics': ['electronics', 'ece'], 'information technology': ['information technology'],
            'aerospace': ['aerospace', 'ae'], 'mining': ['mining', 'mn']
        }

        for branch_name, branch_keywords in branch_mappings.items():
            for keyword in branch_keywords:
                if keyword in query_lower:
                    filters['branch'] = branch_name
                    query_lower = query_lower.replace(keyword, ' ')
                    break
            if filters.get('branch'):
                break

        # Try structured filtering
        colleges = get_colleges_for_air(air, **filters)

        if colleges and len(colleges) > 0:
            print(f"✅ Found {len(colleges)} colleges via structured filtering")

            # Return structured results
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

            result = {
                "air": air,
                "filters_applied": filter_text,
                "total_available": len(colleges),
                "colleges": college_list,
                "method": "structured_filtering",
                "message": f"Found {len(colleges)} colleges matching your criteria."
            }

            print(f"📊 Structured Result: {result['message']}")
            return result
        else:
            print("📄 No structured results found - switching to RAG fallback...")
            # Fall back to RAG
            rag_result = get_rag_result(query)
            if "error" not in rag_result:
                rag_result["method"] = "rag_fallback"
                rag_result["message"] = "No exact matches found in structured search. Here's what the admission data suggests:"
            print(f"📊 RAG Result: {rag_result.get('answer', '')[:100]}...")
            return rag_result

    else:
        print("🤖 General question detected - using RAG directly...")
        # General questions without AIR - use RAG directly
        result = get_rag_result(query)
        print(f"📊 General RAG Result: {result.get('answer', '')[:100]}...")
        return result

if __name__ == "__main__":
    print("=== HYBRID SYSTEM TEST ===")

    test_queries = [
        # Structured queries (should use filtering)
        "Computer science NIT in OBC category for AIR 1000?",
        "IIT Delhi CS open category for AIR 100?",  # Low AIR, should fallback to RAG

        # General questions (should use RAG)
        "What colleges can I get with AIR 500?",
        "Tell me about IIT Delhi admissions"
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")

        result = get_hybrid_result(query)

        if 'colleges' in result:
            print(f"✅ STRUCTURED: Found {result['total_available']} colleges")
            print(f"   Filters: {result.get('filters_applied', 'None')}")
        elif 'answer' in result:
            print(f"✅ RAG: {result['answer'][:100]}...")
        elif 'error' in result:
            print(f"❌ ERROR: {result['error']}")
        else:
            print(f"❓ UNKNOWN: {result}")

    print(f"\n{'='*60}")
    print("🎉 HYBRID SYSTEM COMPLETE!")
    print("Combines structured filtering + RAG fallback for best results!")