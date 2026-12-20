import os
from dotenv import load_dotenv
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from rag import create_vector_store, retrieve_documents
from evaluation_dataset import EVALUATION_CASES
from ragas import EvaluationDataset, evaluate 
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (Faithfulness, LLMContextRecall, FactualCorrectness)


load_dotenv()   

gemini_api_key = os.getenv("GEMINI_API_KEY")
gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

#Create a gemini client
client = genai.Client(api_key=gemini_api_key)

# Gemini Model used by Ragas as the evaluator

judge_model = ChatGoogleGenerativeAI(model=gemini_model, google_api_key=gemini_api_key)

evaluator_llm = LangchainLLMWrapper(judge_model)

#Load the Knowledge Base
vector_store = create_vector_store()

evaluation_data = []
for case in EVALUATION_CASES:
    question = case["question"]
    
    #Retrieve relevant documents
    documents = retrieve_documents(question, vector_store)
    contexts = [doc.page_content for doc in documents]
    context = "\n".join(contexts)

    prompt = f"""
    You are ShopSmart's customer support assistant.

    Answer using only the following context:
    {context}

    Customer question:
    {question}

    If the answer is unavailable in the context,
    clearly say so.
    """

    response = client.models.generate_content(
        model=gemini_model,
        contents=prompt
    )

    evaluation_data.append({
        "user_input": question,
        "retrieved_contexts": contexts,
        "response": response.text,
        "reference": case["reference"]
    })

# Convert data into ragas EvaluationDataset format
dataset = EvaluationDataset.from_list(evaluation_data)

#Run evaluation using Ragas
results = evaluate(
    dataset=dataset,
    metrics=[Faithfulness(), LLMContextRecall(), FactualCorrectness()],
    llm=evaluator_llm
)   

print("=====RAG Evaluation Results:====")
print(results)