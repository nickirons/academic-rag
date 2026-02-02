import streamlit as st
from dotenv import load_dotenv
from rag_engine import build_chain
from concept_manager import extract_concepts_from_text
import json
import os
from PyPDF2 import PdfReader

load_dotenv()

SESSION_ID = "streamlit_session"
COURSE_MAP_FILE = os.path.join(os.path.dirname(__file__), "course_map.json")

def save_course_map():
    """Save course_map to a JSON file."""
    with open(COURSE_MAP_FILE, "w") as f:
        json.dump(st.session_state.course_map, f, indent=2)

def load_course_map():
    """Load course_map from JSON file if it exists."""
    if os.path.exists(COURSE_MAP_FILE):
        with open(COURSE_MAP_FILE, "r") as f:
            return json.load(f)
    return {}

def main():
    st.set_page_config(page_title="AI Super-Tutor", layout="wide")
    
    if "course_map" not in st.session_state:
        st.session_state.course_map = load_course_map()       
    if "active_week" not in st.session_state:
        st.session_state.active_week = None
    if "qa_chain" not in st.session_state:
        with st.spinner("Loading database..."):
            st.session_state.qa_chain = build_chain()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    #Sidebar
    with st.sidebar:
        st.header("Syllabus Manager")
        
       #ADD NEW CONTENT
        with st.expander("Add New Week"):
            new_week_name = st.text_input("Week Name (e.g., 'Concurrency')")
            
            # allow multiple files
            uploaded_files = st.file_uploader(
                "Upload Slides (PDF)", 
                type="pdf", 
                accept_multiple_files=True
            )
            
            if st.button("Generate Study Plan"):
                if new_week_name and uploaded_files:
                    with st.spinner("Scanning PDFs for concepts..."):
                        
                        #Combine pdfs intoone
                        all_text = ""
                        for pdf_file in uploaded_files:
                            reader = PdfReader(pdf_file)
                            for page in reader.pages:
                                all_text += (page.extract_text() or "") + "\n"
                        
                        data = extract_concepts_from_text(all_text)
                        unique_concepts = list(set(data["concepts"]))
                        
                        st.session_state.course_map[new_week_name] = {
                            "total_progress": 0.0,
                            "concepts": {c: 0.0 for c in unique_concepts} 
                        }
                        
                        save_course_map()
                        
                        st.success(f"Added {len(unique_concepts)} unique concepts from {len(uploaded_files)} files!")
                        st.rerun()

        st.divider()

        # Progress Bars
        st.header("Your Progress")
        
        if not st.session_state.course_map:
            st.info("No weeks added yet. Upload a PDF above!")
            
        for week, data in st.session_state.course_map.items():
            st.subheader(f"{week}")
            st.progress(data["total_progress"])
            
            col1, col2, col3 = st.columns([2, 2, 1])
            
            # Learn button
            if col1.button(f"Learn", key=f"learn_{week}"):
                st.session_state.active_week = week
                st.session_state.study_mode = "learning"
                st.rerun() # Refresh to update title
                
            # Teach button
            if col2.button(f"Teach", key=f"teach_{week}"):
                st.session_state.active_week = week
                st.session_state.study_mode = "teaching"
                st.rerun() # Refresh to update  title
            
            #Delete Week
            if col3.button("Delete", key=f"delete_{week}"):
                del st.session_state.course_map[week]
                save_course_map()  #Save after deletion
                st.rerun()
            
            with st.expander("View Concepts"):
                for concept, score in data["concepts"].items():
                    col1, col2 = st.columns([3, 1])
                    col1.caption(concept)
                    col2.caption(f"{int(score * 100)}%")
                    st.progress(score)

    #Chat area
    st.title("AI Super-Tutor")
    
    if st.session_state.active_week:
        st.caption(f"CURRENT FOCUS: **{st.session_state.active_week}**")
    else:
        st.caption("Ask questions about your academic documents")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask a question (or say 'Start' to begin)"):
        # 1. Add User Message to UI
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Default: Librarian Mode
        tutor_instruction = "You are a helpful academic assistant. Answer based on the context."
        
        # Check if we are in a specific Week
        if st.session_state.active_week:
            week_data = st.session_state.course_map[st.session_state.active_week]
            concept_list = list(week_data["concepts"].keys())
            
            # MODE LEARNING
            if st.session_state.get("study_mode") == "learning":
                tutor_instruction = (
                    f"You are an energetic Tutor for: '{st.session_state.active_week}'.\n"
                    f"YOUR SYLLABUS: {concept_list}\n"
                    "YOUR GOAL: Guide the user through these concepts one by one. "
                    "Explain briefly, then ask a checking question. Lead the conversation."
                )
            
            # TEACHING Mode
            elif st.session_state.get("study_mode") == "teaching":
                tutor_instruction = (
                    f"You are a curious, novice student named 'Neo'. The User is your Professor.\n"
                    f"TOPIC: {st.session_state.active_week}\n"
                    f"CONCEPTS TO LEARN: {concept_list}\n"
                    "YOUR GOAL: You want to learn these concepts. Act slightly confused but eager.\n"
                    "INSTRUCTIONS:\n"
                    "1. Pick one concept from the list and ask the user to explain it to you in simple terms.\n"
                    "2. When they explain, ask a 'dumb' clarifying question (e.g., 'Wait, is that like [analogy]?').\n"
                    "3. If they explain it well, thank them and ask about the next concept.\n"
                    "4. NEVER lecture the user. YOU are the student. Make them work for it."
                )

        # 2. Generate Assistant Response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                config = {"configurable": {"session_id": SESSION_ID}}
                
                # *** THIS IS KEY ***
                # We pass the 'tutor_instruction' string into the 'tutor_goal' slot 
                # inside rag_engine.py
                response = st.session_state.qa_chain.invoke(
                    {"question": prompt, "tutor_goal": tutor_instruction}, 
                    config=config
                )
                st.markdown(response)
        
        # 3. Save Assistant Message
        st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    main()