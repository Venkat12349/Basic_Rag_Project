"""Simple Streamlit UI for the RAG project. Run: streamlit run app.py"""
import streamlit as st

from rag import INDEX_DIR, answer

st.set_page_config(page_title="RAG Q&A", page_icon="📚")
st.title("📚 Chat with your documents")

if not (INDEX_DIR / "vectors.npy").exists():
    st.warning("No index found. Put files in `data/` and run `python rag.py ingest` first.")
    st.stop()

question = st.text_input("Ask a question about your documents")

if question:
    with st.spinner("Searching and thinking..."):
        reply, hits = answer(question)
    st.markdown(reply)
    with st.expander("Retrieved chunks"):
        for h in hits:
            st.markdown(f"**{h['source']}**, page {h['page']} (score {h['score']:.2f})")
            st.write(h["text"])
            st.divider()
