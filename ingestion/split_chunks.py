from llama_index.core.node_parser import SentenceSplitter

def get_chunker():
    return SentenceSplitter(
        chunk_size=512,
        chunk_overlap=50
    )

def split_docs(docs):
    splitter = get_chunker()
    nodes = splitter.get_nodes_from_documents(docs)
    return nodes