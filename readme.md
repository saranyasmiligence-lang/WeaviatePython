Methods to connect Weaviate Client
    Cloud URL? → connect_to_weaviate_cloud()
    localhost / Docker? → connect_to_local()
    anything else (server/k8s)? → connect_to_custom()

https://academy.weaviate.io/

Weaviate Objects
    An 'object' is an entry in a vector database.
    A Weaviate object has three key components:
        ID: A unique identifier (in UUID format)
        Properties: Key/value pairs containing your actual data (like columns in a traditional database)
        Vector: A high-dimensional numerical representation (embedding) of the object's meaning
    Like a 'row' in a relational database, each object represents a single "entry", or unit of information for storage and search.

Collections
    A 'collection' organizes objects into distinct sets of information, like a table in a relational database.
    Each collection includes:
        Metadata (configuration): Defines the collection's structure and behavior, including AI model integrations and indexing strategies
        Indexes: Catalogs that speed up data retrieval and filtering
        Object store: Where your actual objects live
    
    Collections let you organize different types of data separately. You might have one collection for "Movies," another for "Books," and a third for "User Reviews," each with its own objects, configuration and behavior.

Vectors
    A vector embedding captures the meaning of an object as a series of numbers. This representation enables similarity-based search.

    An "embedding model" transforms your input into vectors. For example, the text "You're a wizard, Harry!" might become the vector [0.0134, 0.8723, -0.4532, …, 0.5842]. This is also called putting an object into a "high-dimensional vector space", because each vector has many numbers (dimensions), and thus a vector can be thought of as a point in this space.

Indexes
    A database 'index' is a catalog that speeds up queries. Each collection maintains its own indexes.

    Different indexes serve different purposes:
        Vector indexes: Organize vectors for faster similarity searches
        Searchable (inverted) indexes: Speed up traditional text-based searches (BM25 searches)
        Filterable (inverted) indexes: Accelerate filtering by property values, or specific metadata attributes like dates or null states
    Weaviate automatically builds and manages these indexes. But they are configurable, allowing you to optimize them to suit your needs.

Instances
    A running database is often referred to as an 'instance.' This is a conceptual designation regardless of deployment details.
    An instance could be running locally on your laptop, on a single cloud server, or distributed across multiple nodes.
    We'll refer to an 'instance' as your particular Weaviate database that you are working with.

Keyword search
    Keyword search uses a traditional text matching algorithm (BM25) for exact term matching.

Vector search
    Vector search (also called semantic search) identifies similar objects by their meaning, using vector similarity.

Hybrid search
    Hybrid search combines results of a semantic search and a keyword search to produce a blended set of results.

Filter
    Filters can be used to define specific criteria to include or exclude objects from a result set. For example, a filter might only allow objects with a specific word in the title, or objects added to Weaviate on a specific date. Multiple filters can be combined.

Queries and aggregations
    Individual objects can be retrieved with queries, or combined into statistics by aggregations.

    For example, you might want to retrieve 20 best matching customer feedback entries that best match "Bluetooth malfunction" in the "smartphone" category. A query using a semantic search and a filter could do this.

    On the other hand, aggregation could produce statistics about these results, such as the most commonly occurring words, or the counts of occurrences by month. You could therefore obtain statistics about these entries by running an aggregation with the same semantic search and a filter.

Retrieval augmented generation (RAG)
    In retrieval augmented generation (RAG), additional information or "context" is passed to the generative AI model along with a task.
    
    The context is retrieved from a trusted data source, so that the generated text can be based on accurate and up-to-date information.
    
    Weaviate simplifies the RAG workflow by combining the retrieval and generation steps into one.
    
    Send your search query and task to Weaviate, and it coordinates the retrieval of context, augmentation of the task with the context, and the generation of a response.

Retrieve server meta information
    metainfo = client.get_meta()
    print(json.dumps(metainfo, indent=2))

Properties
    Properties are the object attributes that you want to store in the collection. Each property has a name and a data type.
    The correlation between the data types and their Weaviate counterparts is crucial for successful ingestion. Here are mappings of the common types:
        str : DataType.TEXT
        int : DataType.INT
        float : DataType.NUMBER
        bool : DataType.BOOL
        datetime : DataType.DATE
        list[str] : DataType.TEXT_ARRAY
        list[int] : DataType.INT_ARRAY
        list[float] : DataType.NUMBER_ARRAY
        list[bool] : DataType.BOOL_ARRAY
        list[datetime] : DataType.DATE_ARRAY
    Auto-schema
        Weaviate can also automatically infer the schema from data as needed

Filters
    Filters allow you to narrow down search results based on specific criteria, such as properties or metadata.
    you can combine multiple filters with and or or conditions to further narrow down the results.

'Grouped task' generation
    A 'grouped task' generation performs RAG queries on the set of retrieved objects. This is useful when you want to transform the set of objects as a whole, with one prompt.

    RAG queries are accessed in Weaviate through the generate submodule of the collection object. Each generative query performs RAG in addition to the regular search query.

    For grouped_task queries, provide the prompt to the grouped_task parameter. This instructs Weaviate to pass to the generative AI model:

    text properties from all retrieved objects, and
    the prompt

    grouped_properties: You can also pass on a list of properties to be used, as the grouped_properties parameter. This can reduce the amount of data passed on to the generative AI model and omit irrelevant properties.

    Response object
        A RAG query with the grouped_task parameter returns a response with an additional generative.text attribute. This attribute contains the generated output for the set of objects.
    
Artificial Intelligence
    The provided text explains different terms in artificial intelligence (AI), moving from the general to the specific:
    Artificial Intelligence (AI): The overall field of building machines that can mimic human intelligence.
    Machine Learning (ML): A way of creating AI systems where the machine learns patterns from data, rather than being given strict rules.
    Deep Learning (DL): A specialized type of machine learning that uses complex, multi-layered structures. This is behind most recent breakthroughs in AI.
    Neural Networks (NN): The specific design or architecture used in deep learning models, made of interconnected layers of "neurons." 
    In simple terms:
        Think of AI as the entire cake. Machine Learning is a recipe for making the cake that involves learning from ingredients. Deep Learning is a specific, more advanced version of that recipe, and a Neural Network is the structure of the cake itself (the layers). 
    For the purpose of your course, "AI model" is used as a simple umbrella term to cover all these tools. The main types you'll use are:
        Generative models: Used to create or transform information (like writing text or generating images).
        Embedding models: Used to find relevant information or context. 

How generative AI models work
    Deep learning models take a numerical input, transform it through its "hidden layers", and produce a numerical output. But generative models turn input texts into output texts - seemingly a very different task.

    here are two very important factors that allow generative models to do this. One is tokenization, and the other is auto-regressive generation.

Tokenization
    Inputs to deep learning models are numerical while generative models take text inputs. Tokenization is the first step in converting text into a series of numerical values.

    Take an input such as Explain tokenization like I am five.. A generative model may "tokenize" this input like so: Explain| token|ization| like| I| am| five

    each part is a unique "token", which can be thought as a minimum unit of understanding for the model. The model can then replace each token with a unique integer. Once it adds a special token at the start and the end of the input, that sequence becomes the model's input. The input might be:

    [200264, 176289, 6602, 2860, 1299, 357, 939, 6468, 13, 200265]

    Note: each model will have its own tokenizer that behaves differently.

The Autoregression Loop
    The magic happens in how the model uses its own output as part of the next input. This creates a continuous loop that builds a full response:
    Step 1 (Input): You give the model a prompt (e.g., "The capital of France is...").
    Step 2 (Predict): The model reads the prompt and predicts the next most likely token is "Paris".
    Step 3 (Feedback Loop): "Paris" is added to the original prompt. The model now reads the entire sequence ("The capital of France is Paris") to decide what word should come next (e.g., "."), which it adds to the sequence.
    Step 4 (Stop): This loop continues until the model generates a special "stop" token, indicating the answer is complete.
    Real-world example: This is similar to how a speaker builds a sentence in real-time. They say a few words, listen to what they just said, and use that context to decide what the next words should be.
    
    Context Length: The Model's Short-Term Memory
        The text mentions "context length" as a limit on how much information the model can look at simultaneously during the autoregression loop.
        Real-world example: It is like having a desk where you can only fit 20 pages of notes. If you keep adding new notes (generated tokens) to one end, older notes (the very beginning of your prompt) might eventually fall off the other end if the sequence gets too long.

Why Use Generative Models?
    By repeating this simple one-token-at-a-time task thousands of times, these models can perform a wide variety of sophisticated tasks—writing code, translating languages, and summarizing text—without needing specialized training for each task.

Key Takeaway: Pattern Matching
    The text emphasizes that models are performing incredibly complex pattern matching using billions of parameters. They aren't "thinking" or "understanding" in a human sense; they are just masters of probability and sequence prediction.
    
    Real-world example: Think of a master chess player who doesn't just think one move ahead, but recognizes millions of complex patterns instantly to choose the most statistically advantageous next move. The AI operates similarly with language.

