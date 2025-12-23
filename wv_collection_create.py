from weaviate.classes.config import Configure, Property, DataType
from wv_client_conn import get_client

client = get_client()
try:
    client.collections.create(
        name="Movies",
        properties=[
            Property(name="title", data_type=DataType.TEXT),
            Property(name="overview", data_type=DataType.TEXT),
            Property(name="vote_average", data_type=DataType.NUMBER),
            Property(name="genre_ids", data_type=DataType.INT_ARRAY),
            Property(name="release_date", data_type=DataType.DATE),
            Property(name="tmdb_id", data_type=DataType.INT),
        ],
        vector_config=Configure.Vectors.text2vec_cohere(model="embed-v4.0"),
        generative_config=Configure.Generative.cohere(model="command-a-03-2025")
    )

    print("Collection created!")
finally:
    client.close()
