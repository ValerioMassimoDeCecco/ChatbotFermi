from flask import Flask, render_template, request, jsonify
from rag_system import RAGSystem

app = Flask(__name__)

# Inizializza RAG
rag = RAGSystem(
    pdf_folder="./pdf_documents",
    model_name="gemma3:1b",
    embedding_model="nomic-embed-text"
)
rag.process_new_pdfs()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    question = data.get("message", "")
    
    if not question:
        return jsonify({"error": "Messaggio vuoto"}), 400
    
    result = rag.ask(question)
    
    return jsonify({
        "answer": result["answer"],
        "sources": result["sources"]
    })


@app.route("/reload", methods=["POST"])
def reload_pdfs():
    n = rag.process_new_pdfs()
    return jsonify({
        "message": f"Caricati {n} nuovi PDF",
        "stats": rag.get_stats()
    })


@app.route("/stats")
def stats():
    return jsonify(rag.get_stats())


@app.route("/documents")
def list_documents():
    files = []
    for f in rag.pdf_folder.glob("*.pdf"):
        files.append({
            "name": f.name,
            "size": f"{f.stat().st_size / 1024:.1f} KB"
        })
    return jsonify(files)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)