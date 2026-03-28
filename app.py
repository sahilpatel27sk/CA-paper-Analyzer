import streamlit as st
import pdfplumber
import re
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from fpdf import FPDF
from io import BytesIO
import traceback

# -------------------------------
# 1. Extract Q&A from PDF
# -------------------------------
def extract_qa_from_pdf(pdf_file):
    with pdfplumber.open(pdf_file) as pdf:
        text = ""
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    
    # Flexible pattern for Q & A
    lines = text.split('\n')
    qa_pairs = []
    current_q = None
    current_a = []
    in_answer = False
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Question marker
        if re.match(r'^(?:Q\.?\s*\d*\.?\s*|Question\s*\d*\.?\s*)', line, re.I):
            if current_q and current_a:
                qa_pairs.append((current_q, ' '.join(current_a)))
            current_q = re.sub(r'^(?:Q\.?\s*\d*\.?\s*|Question\s*\d*\.?\s*)', '', line)
            current_a = []
            in_answer = False
        
        # Answer marker
        elif re.match(r'^(?:Ans\.?|Answer|Solution)\s*:?', line, re.I):
            in_answer = True
            ans_part = re.sub(r'^(?:Ans\.?|Answer|Solution)\s*:?', '', line)
            current_a.append(ans_part)
        
        elif in_answer:
            current_a.append(line)
        
        elif current_q:
            current_q += ' ' + line
    
    if current_q and current_a:
        qa_pairs.append((current_q, ' '.join(current_a)))
    
    return [(q.strip(), a.strip()) for q, a in qa_pairs if q and a]

# -------------------------------
# 2. Group similar questions
# -------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

def group_questions(qa_pairs_list, threshold=0.75):
    all_qs = []
    doc_indices = []
    for doc_idx, pairs in enumerate(qa_pairs_list):
        for q, a in pairs:
            all_qs.append(q)
            doc_indices.append(doc_idx)
    
    if not all_qs:
        return {}
    
    model = load_model()
    embeddings = model.encode(all_qs, show_progress_bar=False)
    sim = cosine_similarity(embeddings)
    
    clusters = {}
    visited = set()
    for i in range(len(all_qs)):
        if i in visited:
            continue
        cluster = [i]
        visited.add(i)
        for j in range(i+1, len(all_qs)):
            if j not in visited and sim[i][j] >= threshold:
                cluster.append(j)
                visited.add(j)
        clusters[i] = cluster
    
    cluster_data = {}
    for seed, members in clusters.items():
        doc_set = set()
        q_list = []
        a_list = []
        for idx in members:
            doc_set.add(doc_indices[idx])
            q_list.append(all_qs[idx])
            # Find corresponding answer
            doc_idx = doc_indices[idx]
            # Locate the question in the document's qa list
            for q, a in qa_pairs_list[doc_idx]:
                if q == all_qs[idx]:
                    a_list.append(a)
                    break
        cluster_data[seed] = {
            'questions': q_list,
            'answers': a_list,
            'doc_count': len(doc_set),
            'sample_q': q_list[0],
            'sample_a': a_list[0]
        }
    return cluster_data

# -------------------------------
# 3. Apply amendments
# -------------------------------
def apply_amendments(answer, mapping_df):
    if mapping_df is None or mapping_df.empty:
        return answer
    for _, row in mapping_df.iterrows():
        old = row['old_text']
        new = row['new_text']
        answer = answer.replace(old, new)
    return answer

# -------------------------------
# 4. Generate PDF (Improved Unicode & error handling)
# -------------------------------
def create_pdf(repetitive, never_asked, amendments_df):
    """
    Generates a PDF with the results. Uses a built-in font; if you need non-Latin,
    you can add a TrueType font like DejaVu (see comments in code).
    """
    class PDF(FPDF):
        def header(self):
            self.set_font('Arial', 'B', 16)
            self.cell(0, 10, 'CA Exam Concept Analysis', ln=True, align='C')
            self.ln(10)

    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    
    # If you need Unicode (e.g., Hindi), uncomment these lines and place DejaVuSansCondensed.ttf in your repo
    # pdf.add_font('DejaVu', '', 'DejaVuSansCondensed.ttf', uni=True)
    # pdf.set_font('DejaVu', '', 12)
    # else use Arial (supports basic English)
    pdf.set_font('Arial', size=12)
    
    # Section 1: Highly Repetitive
    pdf.set_font('Arial', 'B', 14)
    pdf.cell(0, 10, '1. Highly Repetitive Concepts', ln=True)
    pdf.set_font('Arial', size=11)
    for i, item in enumerate(repetitive):
        # Escape potentially problematic characters
        q_text = item['sample_q'].encode('latin1', errors='replace').decode('latin1')
        pdf.multi_cell(0, 8, f"Concept {i+1}: {q_text}")
        ans = apply_amendments(item['sample_a'], amendments_df)
        ans = ans.encode('latin1', errors='replace').decode('latin1')
        if len(ans) > 800:
            ans = ans[:800] + "..."
        pdf.multi_cell(0, 8, f"Sample Answer (amended): {ans}")
        pdf.ln(4)
    
    pdf.add_page()
    pdf.set_font('Arial', 'B', 14)
    pdf.cell(0, 10, '2. Rare / Never Asked Concepts', ln=True)
    pdf.set_font('Arial', size=11)
    for i, item in enumerate(never_asked):
        q_text = item['sample_q'].encode('latin1', errors='replace').decode('latin1')
        pdf.multi_cell(0, 8, f"Concept {i+1}: {q_text}")
        ans = apply_amendments(item['sample_a'], amendments_df)
        ans = ans.encode('latin1', errors='replace').decode('latin1')
        if len(ans) > 800:
            ans = ans[:800] + "..."
        pdf.multi_cell(0, 8, f"Sample Answer (amended): {ans}")
        pdf.ln(4)
    
    # Output to bytes
    output = BytesIO()
    pdf.output(output)
    return output.getvalue()

# -------------------------------
# 5. Streamlit UI
# -------------------------------
st.set_page_config(page_title="CA Concept Analyzer", layout="wide")
st.title("📘 CA Exam Concept Analyzer")
st.markdown("Upload past papers, mock tests, and RTPs (PDFs with Q&A). The tool groups similar questions and highlights repetitive vs. rare concepts.")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Similarity threshold (higher = stricter grouping)", 0.5, 0.95, 0.75)
    rep_cutoff = st.slider("Repetitive cutoff (% of documents)", 0, 100, 30) / 100.0
    st.write("---")
    st.header("Amendments (optional)")
    amend_file = st.file_uploader("CSV with columns: old_text, new_text", type=['csv'])
    amend_df = None
    if amend_file:
        amend_df = pd.read_csv(amend_file)
        st.success(f"Loaded {len(amend_df)} amendment rules")

uploaded = st.file_uploader("Choose PDF files", type=['pdf'], accept_multiple_files=True)

if uploaded and st.button("Analyze"):
    try:
        with st.spinner("Extracting Q&A from PDFs..."):
            all_qa = []
            for f in uploaded:
                qa = extract_qa_from_pdf(f)
                if qa:
                    all_qa.append(qa)
                else:
                    st.warning(f"No Q&A found in {f.name}. Check formatting.")
            if not all_qa:
                st.error("No valid Q&A extracted. Ensure PDFs contain clearly marked Q. and Ans.")
                st.stop()
            st.success(f"Extracted from {len(all_qa)} documents.")
        
        with st.spinner("Grouping concepts..."):
            clusters = group_questions(all_qa, threshold)
            if not clusters:
                st.error("No groups formed. Try lowering the similarity threshold.")
                st.stop()
        
        total_docs = len(all_qa)
        repetitive = []
        never_asked = []
        for data in clusters.values():
            if data['doc_count'] / total_docs >= rep_cutoff:
                repetitive.append(data)
            else:
                never_asked.append(data)
        
        st.write(f"**{len(repetitive)} repetitive concepts** (≥ {rep_cutoff*100:.0f}% documents)")
        st.write(f"**{len(never_asked)} rare concepts**")
        
        with st.spinner("Generating PDF..."):
            pdf_bytes = create_pdf(repetitive, never_asked, amend_df)
        
        st.download_button(
            "📥 Download Analysis PDF",
            data=pdf_bytes,
            file_name="ca_concept_analysis.pdf",
            mime="application/pdf"
        )
        
        # Optional: Show a text preview in case PDF fails (fallback)
        with st.expander("Preview repetitive concepts"):
            for i, item in enumerate(repetitive[:5]):
                st.write(f"**{i+1}.** {item['sample_q']}")
                st.caption(f"Appears in {item['doc_count']}/{total_docs} documents")
        
        # If you want a text fallback in case PDF generation fails, you can add a button to download as text
        if st.button("Download as Text (fallback)"):
            text_output = "CA CONCEPT ANALYSIS\n\n"
            text_output += "HIGHLY REPETITIVE CONCEPTS\n"
            for i, item in enumerate(repetitive):
                text_output += f"{i+1}. {item['sample_q']}\n"
                ans = apply_amendments(item['sample_a'], amend_df)
                text_output += f"Sample Answer: {ans}\n\n"
            text_output += "\nRARE / NEVER ASKED CONCEPTS\n"
            for i, item in enumerate(never_asked):
                text_output += f"{i+1}. {item['sample_q']}\n"
                ans = apply_amendments(item['sample_a'], amend_df)
                text_output += f"Sample Answer: {ans}\n\n"
            st.download_button("Download Text File", data=text_output, file_name="ca_analysis.txt", mime="text/plain")
    
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.code(traceback.format_exc())
