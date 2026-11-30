
from backend.services.hypergraph_service import HyperGraphService


chunks = [
    {
        "text": (
            "Kathmandu is the capital of Nepal. "
            "Kathmandu is located in Bagmati Province."
        ),
        "source": "nepal_geography.pdf",
        "page": 2,
        "chunk_index": 0,
    },
    {
        "text": (
            "Pokhara is a city in Nepal. "
            "It is known for its natural scenery."
        ),
        "source": "nepal_geography.pdf",
        "page": 3,
        "chunk_index": 1,
    },
]

graph = HyperGraphService(
    graph_path="data/hypergraph/test_graph.json"
)

summary = graph.add_document_chunks(chunks, replace=True)
graph.save()

print("Graph created:", summary)

loaded_graph = HyperGraphService(
    graph_path="data/hypergraph/test_graph.json"
)
loaded_graph.load()

query = "Where is Kathmandu located?"
results = loaded_graph.retrieve(query, top_k=3)

print("\nRetrieved knowledge:")

for result in results:
    print(f"Score: {result['score']}")
    print(f"Entities: {result['entities']}")
    print(f"Content: {result['text']}")
    print(f"Source: {result['source']}, page {result['page']}")
    print()

print("Context for the LLM:")
print(loaded_graph.format_context(results))
