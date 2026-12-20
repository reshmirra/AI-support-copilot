import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pathlib import Path
from rag import create_vector_store, get_context
from langfuse import get_client, propagate_attributes

load_dotenv()


gemini_api_key = os.getenv("GEMINI_API_KEY")

gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

st.set_page_config(page_title="Support Copilot", page_icon=":robot_face:", layout="wide", initial_sidebar_state="expanded")

st.title("Shopping Support Copilot")
st.caption("This is AI-powered shopping support copilot that can help you with your shopping queries like product recommendations, price comparisons, and more.")

#Validate Gemini API Key
if not gemini_api_key:
    st.error("GEMINI_API_KEY is not set. Please set it in the .env file.")
    st.stop()

#Create a gemini client
client = genai.Client(api_key=gemini_api_key)
langfuse=get_client()

# Load Promt templates
#prompt_path = Path("prompts/support_prompt_v1.txt")
#prompt_template = prompt_path.read_text(encoding="utf-8")

#Load Prompt from langfuse
support_prompt = langfuse.get_prompt(
     "smart-shopping assistant",
     label="production"
)

# create vector store one per streamlit session
@st.cache_resource
def load_knowledge_base():
    return create_vector_store()
vector_store = load_knowledge_base()

# Create a text input box for user queries
user_query = st.text_input("Enter your shopping query:", placeholder="e.g., Recommend me a good laptop under $1000")

#generate a response from the Gemini API when the user submits a query
if st.button("Generate Answer"):
    if user_query:
            try:
                with propagate_attributes(trace_name="support_request"), langfuse.start_as_current_observation(
                     as_type="span", 
                     name="support_request", 
                     input={"question": user_query}) as request_span:
                    
                    #1. Retrieve relevant policy documents 
                    with langfuse.start_as_current_observation(
                        as_type="retriever",
                        name="policy_retriever",
                        input={"question": user_query}) as retriever_span:

                        with st.spinner("Searching knowledge base..."):
                            context, sources = get_context(user_query, vector_store)
                            retriever_span.update(output={"context": context, "sources": sources})

                    #2. Build prompt        
                    #prompt = prompt_template.format(context=context, question=user_query)
                    prompt = support_prompt.compile(context=context, question=user_query)

                    #3. Generate answer using Gemini API
                    with langfuse.start_as_current_observation(
                        as_type="generation",
                        name="gemini_response_generator",
                        model=gemini_model,
                        input={"question": user_query}) as generation:
                            with st.spinner("Generating response..."):
                                response = client.models.generate_content(
                                model=gemini_model,
                                contents=prompt
                                )
                                answer = response.text or ""    
                                #capture token usage when returned by the Gemini API
                                usage_metadata = getattr(response, "usage_metadata", None)
                                usage = {}
                                if usage_metadata:
                                     input_tokens = getattr(usage_metadata, "prompt_token_count", None)
                                     output_tokens = getattr(usage_metadata, "candidates_token_count", None)
                                     total_tokens = getattr(usage_metadata, "total_token_count", None)
                                     if input_tokens is not None:
                                         usage["input_tokens"] = input_tokens
                                     if output_tokens is not None:
                                         usage["output_tokens"] = output_tokens
                                     if total_tokens is not None:
                                         usage["total_tokens"] = total_tokens
                                generation.update(output={"answer": answer,"retrieved_sources": sources},
                                    usage_details=usage,)

                    # Record the final answer on the whole request too
                    request_span.update(output={"answer": answer, "sources": sources})

                    st.success("Answer generated successfully!")
                    st.write(answer)
                    st.subheader("Retrieved Sources:")
                    for source in sources:
                        st.write(f"- {source}") 
                    if usage:
                        st.caption(f"Tokens - Input: {usage.get('input_tokens', 'N/A')} | "
                                   f"Output: {usage.get('output_tokens', 'N/A')} | "
                                   f"Total: {usage.get('total_tokens', 'N/A')} | ")
                        st.write(usage)

            except Exception as e:
                st.error(f"Error generating answer: {e}")
    else:
        st.warning("Please enter a query before generating an answer.")
