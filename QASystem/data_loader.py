import pandas as pd
import os
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"

def load_josaa_data():
    """
    Load all JOSAA round data from Excel files into a dictionary of DataFrames.
    Keys: 'r1', 'r2', ..., 'r6'
    """
    rounds = {}
    for round_num in range(1, 7):
        filename = f"josaa_round1_2016_2024_r{round_num}.xlsx"
        filepath = DATA_DIR / filename
        if filepath.exists():
            df = pd.read_excel(filepath)
            # Assuming columns: 'Institute', 'Academic Program Name', 'Quota', 'Seat Type', 'Gender', 'Opening Rank', 'Closing Rank', 'Year', 'Round'
            # Clean column names if needed
            df.columns = df.columns.str.strip()
            # Convert rank columns to numeric
            df['Opening Rank'] = pd.to_numeric(df['Opening Rank'], errors='coerce')
            df['Closing Rank'] = pd.to_numeric(df['Closing Rank'], errors='coerce')
            rounds[f'r{round_num}'] = df
        else:
            print(f"File {filename} not found.")
    return rounds

# Load data once (lazy loading to avoid startup delays)
JOSAA_DATA = None

def get_josaa_data():
    global JOSAA_DATA
    if JOSAA_DATA is None:
        JOSAA_DATA = load_josaa_data()
    return JOSAA_DATA

def get_colleges_for_air(air, college_type=None, category=None, branch=None, college=None):
    """
    Get list of colleges/branches available for a given AIR across all rounds and years.
    Supports multiple filters: college_type (NIT/IIT/IIIT), category (OPEN/OBC/SC/ST),
    branch (program name), and specific college name.
    Returns a list of dicts with college details.
    """
    results = []
    josaa_data = get_josaa_data()

    # Define college type filters
    type_filters = {
        'nit': ['National Institute of Technology', 'NIT'],
        'iit': ['Indian Institute of Technology', 'IIT'],
        'iiit': ['Indian Institute of Information Technology', 'IIIT', 'International Institute of Information Technology']
    }

    # Define category/seat type mappings
    category_mappings = {
        'open': ['OPEN', 'Open'],
        'obc': ['OBC-NCL', 'OBC', 'obc-ncl'],
        'sc': ['SC', 'sc'],
        'st': ['ST', 'st'],
        'general': ['OPEN', 'Open'],
        'ews': ['EWS', 'ews']
    }

    for round_name, df in josaa_data.items():
        # Filter where Closing Rank >= air >= Opening Rank
        filtered = df[(df['Closing Rank'] >= air) & (df['Opening Rank'] <= air)]

        # Apply college type filter if specified
        if college_type and college_type.lower() in type_filters:
            type_keywords = type_filters[college_type.lower()]
            type_mask = filtered['Institute'].str.contains('|'.join(type_keywords), case=False, na=False)
            filtered = filtered[type_mask]

        # Apply category/seat type filter if specified
        if category:
            category_lower = category.lower()
            if category_lower in category_mappings:
                seat_types = category_mappings[category_lower]
                category_mask = filtered['Seat Type'].str.upper().isin([s.upper() for s in seat_types])
                filtered = filtered[category_mask]

        # Apply branch/program filter if specified
        if branch:
            branch_mask = filtered['Academic Program Name'].str.contains(branch, case=False, na=False)
            filtered = filtered[branch_mask]

        # Apply specific college filter if specified
        if college:
            college_mask = filtered['Institute'].str.contains(college, case=False, na=False)
            filtered = filtered[college_mask]

        for _, row in filtered.iterrows():
            results.append({
                'institute': row['Institute'],
                'program': row['Academic Program Name'],
                'quota': row.get('Quota', ''),
                'seat_type': row.get('Seat Type', ''),
                'gender': row.get('Gender', ''),
                'opening_rank': row['Opening Rank'],
                'closing_rank': row['Closing Rank'],
                'year': row['Year'],
                'round': round_name
            })
    return results

def predict_round_for_college(college_name, air=None):
    """
    Predict the round in which a college/branch might be available.
    If air is provided, find the earliest round where it was available at that AIR.
    Otherwise, find the most common round for that college.
    """
    josaa_data = get_josaa_data()
    if air:
        for round_num in range(1, 7):
            df = josaa_data.get(f'r{round_num}')
            if df is not None:
                filtered = df[(df['Institute'].str.contains(college_name, case=False, na=False)) &
                              (df['Closing Rank'] >= air) & (df['Opening Rank'] <= air)]
                if not filtered.empty:
                    return f"Round {round_num}"
        return "Not available at this AIR"
    else:
        # Find most common round for the college
        all_rounds = []
        for round_name, df in josaa_data.items():
            filtered = df[df['Institute'].str.contains(college_name, case=False, na=False)]
            if not filtered.empty:
                all_rounds.extend([round_name] * len(filtered))
        if all_rounds:
            most_common = max(set(all_rounds), key=all_rounds.count)
            return f"Most commonly in {most_common.replace('r', 'Round ')}"
        return "College not found in data"