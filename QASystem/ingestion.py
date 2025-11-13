
from haystack import Pipeline, Document
from haystack.components.writers import DocumentWriter
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.embedders import SentenceTransformersDocumentEmbedder
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore
from haystack.components.converters import PyPDFToDocument
from pathlib import Path # type: ignore
import os
from dotenv import load_dotenv
from QASystem.utility import pinecone_config
from QASystem.data_loader import get_josaa_data
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"

def ingest(document_store):
	# First, ingest PDF data
	#configuring pinecone database
	'''document_store = PineconeDocumentStore(
		environment="gcp-starter",
		index="default",
		namespace="default",
		dimension=768
	)
	'''

	#creating a pipeline object for PDF
	indexing_pdf = Pipeline()

	#adding the components in pipeline
	indexing_pdf.add_component("converter", PyPDFToDocument())
	indexing_pdf.add_component("splitter", DocumentSplitter(split_by="word", split_length=100, split_overlap=10))
	indexing_pdf.add_component("embedder", SentenceTransformersDocumentEmbedder())
	indexing_pdf.add_component("writer", DocumentWriter(document_store))

	#coneecting all the components of pipeline
	indexing_pdf.connect("converter", "splitter")
	indexing_pdf.connect("splitter", "embedder")
	indexing_pdf.connect("embedder", "writer")

	# Store the PDF data as embeddings in the database (if PDF exists)
	pdf_path = DATA_DIR / "Retrieval-Augmented-Generation-for-NLP.pdf"
	if pdf_path.exists():
		indexing_pdf.run({"converter": {"sources": [pdf_path]}})
	else:
		print(f"PDF file not found: {pdf_path}. Skipping PDF ingestion.")

	# Now, ingest JOSAA data
	josaa_documents = []
	josaa_data = get_josaa_data()
	for round_name, df in josaa_data.items():
		for _, row in df.iterrows():
			content = f"In {round_name.upper()} of year {row['Year']}, {row['Institute']} - {row['Academic Program Name']} (Quota: {row.get('Quota', 'N/A')}, Seat Type: {row.get('Seat Type', 'N/A')}, Gender: {row.get('Gender', 'N/A')}) has opening rank {row['Opening Rank']} and closing rank {row['Closing Rank']}."
			doc = Document(content=content)
			josaa_documents.append(doc)

	# Create pipeline for JOSAA documents
	indexing_josaa = Pipeline()
	indexing_josaa.add_component("embedder", SentenceTransformersDocumentEmbedder())
	indexing_josaa.add_component("writer", DocumentWriter(document_store))

	indexing_josaa.connect("embedder", "writer")

	# Ingest JOSAA documents
	indexing_josaa.run({"embedder": {"documents": josaa_documents}})
 
 
if __name__ == "__main__":
    #loading the environment variable
    '''load_dotenv()
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    os.environ['PINECONE_API_KEY'] = PINECONE_API_KEY
    
    print("Import Successfully")'''
    document_store=pinecone_config()
    
    ingest(document_store)