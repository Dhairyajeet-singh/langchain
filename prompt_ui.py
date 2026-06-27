from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import streamlit as st

from langchain_core.prompts import PromptTemplate

load_dotenv()
st.title("LangChain Research Paper Analyser Chat Model")
st.header("Ask me anything about research papers!")
paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

template = PromptTemplate(
    template = """
    please summarize the research paper titled "{paper_input}" with the following specifications:
    Explanation Style: {style_input}
    Explanation Length: {length_input}
    1. Mathematical Details:
        -Include relevant mathematical equations, derivations, and proofs that are essential for understanding the underlying concepts of the research paper.
        - Explain the mathematical concepts using simple, intutive code snippets where applicable.
    2. Analogies:
        - Use relatable analogies to simplify complex ideas.
    if certain information is not available in the paper respond with: "Insufficient Information to provide a detailed explanation." instead of guessing.
    Ensure the summary is clear, accurate, and aligned with the provided style and length.
    """,
    input_variables = ["paper_input", "style_input", "length_input"] 
)
if st.button("Generate Summary"):
    model = ChatOpenAI(model_name="gpt-4", temperature=0.7)
    prompt = template.format(paper_input=paper_input, style_input=style_input, length_input=length_input)
    result = model.invoke(prompt)
    st.subheader("Summary:")
    st.write(result.content)

