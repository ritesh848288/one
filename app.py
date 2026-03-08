from flask import Flask, render_template, request
from langchain.prompts import PromptTemplate
from langchain.llms import LlamaCpp
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from src.helper import download_hugging_face_embeddings
from src.prompt import *
from flask import send_from_directory
import os

app = Flask(__name__)

# Load embeddings
print("Loading embeddings...")
embeddings = download_hugging_face_embeddings()

# Load FAISS index
print("Loading FAISS index...")
docsearch = FAISS.load_local("faiss_index", embeddings)

# Prompt template
PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

chain_type_kwargs = {"prompt": PROMPT}

# Load LLaMA model

model_path = os.path.abspath("models/mistral-7b-instruct-v0.2.Q4_K_M.gguf")
""" 
llm = LlamaCpp( 
 model_path = "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",  # your exact filename
  temperature=0.5,
  max_tokens=512,
  n_ctx=1024,
 n_threads=4,      #  use all 4 cores
 n_batch=256,
  verbose=True

"""
llm = LlamaCpp(
    model_path="models/mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    temperature=0.0,
    max_tokens=300,
    n_ctx=2048,
    n_threads=4,          # Your CPU has 4 cores
    n_batch=128,          # Reduce memory pressure
    verbose=False
)
 #  retriever chunks 
retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={
        'k': 3
    }
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs=chain_type_kwargs
)

@app.route("/")
def index():
    return render_template("chat.html")

@app.route('/templates/static/images/<filename>')
def serve_template_images(filename):
    return send_from_directory(
        os.path.join('templates', 'static', 'images'),
        filename
    )
@app.route("/get", methods=["POST"])
def chat():
    msg = request.form["msg"]
    result = qa({"query": msg})
    return str(result["result"])

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)