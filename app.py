import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from transformers import pipeline

@st.cache_resource
def load_generator():

    generator = pipeline(
        "text-generation",
        model="gpt2"
    )

    return generator

@st.cache_resource
def load_embedding_model():

     embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

     return embedding_model


if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("PDF RAG Chatbot")

uploaded_files = st.file_uploader(
    "PDF 업로드",
    type="pdf",
    accept_multiple_files=True
)


if len(uploaded_files) > 0:
    all_documents = []

    for uploaded_file in uploaded_files :
       with open(uploaded_file.name, "wb") as f:

        f.write(uploaded_file.read())

        loader = PyPDFLoader(uploaded_file.name)

        documents = loader.load()

        all_documents.extend(documents)
    st.success("PDF 업로드 완료!")
       
    

    text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
     )
    
    texts = text_splitter.split_documents(all_documents)

    
    
    
    vectorstore = Chroma.from_documents(
         texts,
         load_embedding_model()
     )
    
    st.write("벡터 저장 완료!")

    for message in st.session_state.messages:

       with st.chat_message(message["role"]):
        st.write(message["content"])
     



    query = st.chat_input("질문을 입력하세요")

    if query:

        # 사용자 질문 저장
        st.session_state.messages.append(
            {
                "role": "user",
                "content": query
            }
        )

        # 사용자 말풍선 출력
        with st.chat_message("user"):
            st.write(query)


        # 유사 문서 검색
        results = vectorstore.similarity_search(
            query,
            k=1
        )
        page_number = results[0].metadata["page_label"] + 1
        source = results[0].metadata["source"]

       



        # context 생성
        context = "\n\n".join(
            [doc.page_content for doc in results]
        )
        history = ""

        for message in st.session_state.messages[-4:]:

         history += f"""
         {message["role"]}:
         {message["content"]}
         """



        # prompt 생성
        prompt = f"""
        You are a helpfu AI assistant.

        Previous Conversation:
        {history}

        Context:
        {context}

        Question:
        {query}

        Answer:
        """


        # LLM 실행
        response = load_generator()(
            prompt,
            max_new_tokens=200,
            temperature=0.7,
            repetition_penalty=1.2
        )

        # 답변 추출
        answer = response[0]["generated_text"]

        final_answer = answer.split("Answer:")[-1].strip()




        # assistant 출력
        import time

        with st.chat_message("assistant"):
           
           placeholder = st.empty()

           text = ""

           for word in final_answer.split():
              
              text += word + " "

              placeholder.write(text)

              time.sleep(0.05)

        st.write(f"페이지 : {page_number}")
        st.write(f"출처 : {source}")
        

        # assistant 저장
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": final_answer
            }
        )













