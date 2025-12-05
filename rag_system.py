import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import hashlib
import json


class RAGSystem:
    def __init__(
        self,
        pdf_folder: str = "./pdf_documents",
        db_folder: str = "./vector_db",
        model_name: str = "gemma3:1b",
        embedding_model: str = "nomic-embed-text"
    ):
        self.pdf_folder = Path(pdf_folder)
        self.db_folder = Path(db_folder)
        self.model_name = model_name
        self.processed_file = self.db_folder / "processed_files.json"
        
        # Crea le cartelle se non esistono
        self.pdf_folder.mkdir(parents=True, exist_ok=True)
        self.db_folder.mkdir(parents=True, exist_ok=True)
        
        # Inizializza embeddings con Ollama
        self.embeddings = OllamaEmbeddings(
            model=embedding_model,
            base_url="http://localhost:11434"
        )
        
        # Inizializza LLM
        self.llm = OllamaLLM(
            model=model_name,
            base_url="http://localhost:11434",
            temperature=0.3
        )
        
        # Carica o crea il vector store
        self.vectorstore = self._load_or_create_vectorstore()
        
        # Setup della chain per Q&A
        self.qa_chain = self._setup_qa_chain()
    
    def _get_file_hash(self, filepath: Path) -> str:
        """Calcola hash del file per rilevare modifiche"""
        with open(filepath, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def _load_processed_files(self) -> dict:
        """Carica la lista dei file già processati"""
        if self.processed_file.exists():
            with open(self.processed_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_processed_files(self, processed: dict):
        """Salva la lista dei file processati"""
        with open(self.processed_file, 'w') as f:
            json.dump(processed, f)
    
    def _load_or_create_vectorstore(self):
        """Carica vectorstore esistente o ne crea uno nuovo"""
        if (self.db_folder / "chroma.sqlite3").exists():
            return Chroma(
                persist_directory=str(self.db_folder),
                embedding_function=self.embeddings
            )
        return None
    
    def process_new_pdfs(self) -> int:
        """
        Processa solo i PDF nuovi o modificati.
        Ritorna il numero di documenti aggiunti.
        """
        processed_files = self._load_processed_files()
        documents = []
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        pdf_files = list(self.pdf_folder.glob("*.pdf"))
        new_files = 0
        
        for pdf_path in pdf_files:
            file_hash = self._get_file_hash(pdf_path)
            filename = str(pdf_path)
            
            # Salta se già processato e non modificato
            if filename in processed_files and processed_files[filename] == file_hash:
                print(f"⏭️  Già processato: {pdf_path.name}")
                continue
            
            print(f"📄 Processando: {pdf_path.name}")
            
            try:
                loader = PyPDFLoader(filename)
                pages = loader.load()
                chunks = text_splitter.split_documents(pages)
                documents.extend(chunks)
                processed_files[filename] = file_hash
                new_files += 1
                
            except Exception as e:
                print(f"❌ Errore con {pdf_path.name}: {e}")
        
        # Aggiungi al vectorstore se ci sono nuovi documenti
        if documents:
            if self.vectorstore is None:
                self.vectorstore = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory=str(self.db_folder)
                )
            else:
                self.vectorstore.add_documents(documents)
            
            self.qa_chain = self._setup_qa_chain()
            print(f"✅ Aggiunti {len(documents)} chunk da {new_files} file")
        
        self._save_processed_files(processed_files)
        return new_files
    
    def _setup_qa_chain(self):
        """Configura la chain per le domande"""
        if self.vectorstore is None:
            return None
        
        prompt_template = """Sei un assistente utile. Usa il contesto fornito per rispondere alla domanda.
Se non trovi la risposta nel contesto, dillo chiaramente.

Contesto:
{context}

Domanda: {question}

Risposta:"""
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        return RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(
                search_kwargs={"k": 4}
            ),
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
    
    def ask(self, question: str) -> dict:
        """Fai una domanda al sistema"""
        if self.qa_chain is None:
            return {
                "answer": "⚠️ Nessun documento caricato. Aggiungi PDF alla cartella e ricarica.",
                "sources": []
            }
        
        result = self.qa_chain.invoke({"query": question})
        
        sources = []
        for doc in result.get("source_documents", []):
            source = {
                "file": doc.metadata.get("source", "Sconosciuto"),
                "page": doc.metadata.get("page", "?"),
                "preview": doc.page_content[:200] + "..."
            }
            sources.append(source)
        
        return {
            "answer": result["result"],
            "sources": sources
        }
    
    def get_stats(self) -> dict:
        """Ritorna statistiche sul sistema"""
        processed = self._load_processed_files()
        return {
            "pdf_processati": len(processed),
            "chunks_in_db": self.vectorstore._collection.count() if self.vectorstore else 0,
            "modello": self.model_name
        }