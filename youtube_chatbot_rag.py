from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_core.runnables import RunnableParallel,RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

#========================================
# Indexing (Document Ingestion)
#========================================
ytt_api = YouTubeTranscriptApi()
yt_video_id = 'avoCzARQ5oc'
try:
    transcript = ytt_api.fetch(
        yt_video_id,
        languages=['en']
    )
    transcript_text = " ".join(snippet.text for snippet in transcript) 
except TranscriptsDisabled :
    print('No captions available for this video.')

#=========================================
# Indexing(Text Splitting)
#=========================================
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.create_documents([transcript_text])

#===============================================================
# Indexing(Embedding Generation and Storing in Vector Store)
#===============================================================
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(documents=chunks,embedding=embeddings)


#==============================================================
# Retriever
#=============================================================
retriever = vector_store.as_retriever(search_type='similarity',search_kwargs={'k':4})

#============================================================================
# Augmentation
#============================================================================
llm = ChatOpenAI(model="gpt-4o",temperature=0.2)
prompt = PromptTemplate(
    template="""
        You are a helpful assistant.
        Answer ONLY from the provided transcript context.
        If the answer is insufficient, just say you don't know.

        {context},
        Question : {question}
    """,
    input_variables=['context','question']
)

question = "Is the topic of aliens discussed in this video? if yes then what was discussed"
retrieved_docs = retriever.invoke(question)
context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
final_prompt = prompt.invoke({'context':context_text,'question': question})

#=============================================================================
# Generation
#=============================================================================
answer = llm.invoke(final_prompt)


#==============================================================================
# Building a Chain
#==============================================================================

def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text

parallel_chain = RunnableParallel({
    'context' : retriever | RunnableLambda(format_docs),
    'question' : RunnablePassthrough()
})

# Output is Dictionary : {'context':'','question':''}

parser = StrOutputParser()
main_chain = parallel_chain | prompt | llm | parser
result = main_chain.invoke('Can you summarize the video')
print(result)