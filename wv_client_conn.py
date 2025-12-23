import os
import weaviate
from dotenv import load_dotenv
from weaviate.classes.init import Auth

load_dotenv()
def get_client():
    print(f"Your Weaviate client library version is: {weaviate.__version__}.")
    weaviate_url = os.environ["WEAVIATE_URL"]          # REST endpoint
    weaviate_api_key = os.environ["WEAVIATE_API_KEY"]  # Admin/ReadOnly key
    
    if not weaviate_url or not weaviate_api_key:
        raise RuntimeError("Missing WCD_STUDENT_URL or WCD_STUDENT_KEY in environment")
    
    headers = {
        "X-Cohere-Api-Key": os.getenv("COHERE_APIKEY")
    } 

    client = weaviate.connect_to_weaviate_cloud(
        cluster_url=weaviate_url,
        auth_credentials=Auth.api_key(weaviate_api_key),
        headers=headers,
    )
    # check client library version and info
    # metainfo = client.get_meta()
    # print(json.dumps(metainfo, indent=2))
    # try:
    assert client.is_ready()
    pass
    print("ready?", client.is_ready())
    return client
    # finally:
    #     client.close()
