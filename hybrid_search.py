from weaviate.classes.query import Filter, MetadataQuery
from wv_client_conn import get_client

client = get_client()
try:
    # Configure collection object
    movies = client.collections.use("Movies")

    # Perform query
    response = movies.query.hybrid(
        query="history", limit=5, return_metadata=MetadataQuery(score=True)
    )

    # Inspect the response
    for o in response.objects:
        print(o.properties["title"], o.properties["release_date"].year)  # Print the title and release year (note the release date is a datetime object)
        print(f"Hybrid score: {o.metadata.score:.3f}\n")  # Print the BM25 score of the object from the query

finally:
    client.close()