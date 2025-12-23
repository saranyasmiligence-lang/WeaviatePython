from weaviate.classes.query import Filter, MetadataQuery
from wv_client_conn import get_client
from datetime import datetime, timezone

client = get_client()
try:

    # Configure collection object
    movies = client.collections.use("Movies")

    # Perform query
    response = movies.generate.near_text(
        query="dystopian future",
        limit=5,
        grouped_task="What do these movies have in common?",
        # grouped_properties=["title", "overview"],  # Optional parameter; for reducing prompt length
        return_metadata=MetadataQuery(distance=True),
            filters=Filter.by_property("release_date").greater_than(datetime(2020, 1, 1))
    )

    # Inspect the response
    for o in response.objects:
        print(o.properties["title"], o.properties["release_date"].year)  # Print the title and release year (note the release date is a datetime object)
    print(response.generated,"\n")  # Print the distance of the object from the query

finally:
    client.close()