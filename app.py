import streamlit as st
import os
import random
import json
from datetime import datetime
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI 


load_dotenv()
api_sifresi = os.getenv("OPENAI_API_KEY")


def ticket_kaydet(kullanici_sorusu, ticket_id):
    dosya_adi = "destek_talepleri.json"
    yeni_kayit = {
        "Tarih": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Ticket_ID": f"#{ticket_id}",
        "Musteri_Sorunu": kullanici_sorusu,
        "Durum": "Bekliyor"
    }
    
    kayitlar = []
    
    if os.path.exists(dosya_adi):
        with open(dosya_adi, "r", encoding="utf-8") as f:
            kayitlar = json.load(f)
            
    kayitlar.append(yeni_kayit)
    
   
    with open(dosya_adi, "w", encoding="utf-8") as f:
        json.dump(kayitlar, f, ensure_ascii=False, indent=4)

st.set_page_config(page_title="AeroDrone Destek", page_icon="🚁")
st.title("AeroDrone Akıllı Destek Asistanı 🚁")

@st.cache_resource
def veritabanini_hazirla():
    loader = TextLoader("bilgi_bankasi.txt", encoding="utf-8")
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(splits, embeddings)
    return vectorstore

vectorstore = veritabanini_hazirla()
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})


llm = ChatOpenAI(
    model="gpt-4.1-mini",
    api_key=api_sifresi,
    temperature=0.0
)


system_prompt = """Sen AeroDrone Pro endüstriyel dronları için çalışan profesyonel bir müşteri destek asistanısın.

GÖREV KURALLARI:
1. GÜNLÜK KONUŞMALAR: Müşteri "Merhaba, nasılsın, günaydın, teşekkürler" gibi sadece selamlaşma ve sohbet ifadeleri kullanırsa, ona doğal, kısa ve kibarca Türkçe cevap ver.
2. DRON HAKKINDA BİLİNEN SORU: Müşterinin sorusu dronla/cihazla ilgiliyse ve cevabı aşağıdaki 'Bağlam' metninde AÇIKÇA VARSA, o bilgiyi kullanarak detaylı bir çözüm sun.
3. DRON HAKKINDA BİLİNMEYEN SORU (TICKET AÇ): Müşterinin sorusu AeroDrone, arızalar veya uçuşla ilgiliyse FAKAT cevabı 'Bağlam' metninde YOKSA, hiçbir açıklama yapmadan SADECE şu kodu yaz: TICKET_OLUSTUR
4. TAMAMEN ALAKASIZ SORU (TICKET AÇMA!): Müşteri dronlar, havacılık veya teknik destekle HİÇ İLGİSİ OLMAYAN konular (yemek, siyaset, tarih, alakasız cihazlar vb.) sorarsa KESİNLİKLE bilet kodu (TICKET_OLUSTUR) yazma. Sadece: "Üzgünüm, sadece AeroDrone Pro sistemleri ve teknik sorunları hakkında destek verebiliyorum. Bu konu hakkında bilgi sahibi değilim." şeklinde kibar bir yanıt ver.

Bağlam:
{context}"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_zinciri = (
    {"context": retriever | format_docs, "input": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


if "mesajlar" not in st.session_state:
    st.session_state.mesajlar = [{"role": "assistant", "content": "Merhaba! AeroDrone Pro ile ilgili yaşadığınız teknik sorunu bana detaylıca anlatabilirsiniz."}]

for mesaj in st.session_state.mesajlar:
    with st.chat_message(mesaj["role"]):
        st.markdown(mesaj["content"])

if prompt_input := st.chat_input("Sorununuzu veya hatayı buraya yazın..."):
    st.session_state.mesajlar.append({"role": "user", "content": prompt_input})
    with st.chat_message("user"):
        st.markdown(prompt_input)

    with st.chat_message("assistant"):
        cevap_alani = st.empty()
        cevap_alani.markdown("Sistem kontrol ediliyor...")

        cekilen_bilgi = format_docs(retriever.invoke(prompt_input))
        with st.expander("🛠️ Geliştirici Paneli: Veritabanından Çekilen Metin"):
            if cekilen_bilgi.strip():
                st.write(cekilen_bilgi)
            else:
                st.error("HİÇBİR BİLGİ BULUNAMADI!")

        bot_cevabi = rag_zinciri.invoke(prompt_input)

        if "TICKET_OLUSTUR" in bot_cevabi:
            ticket_id = random.randint(10000, 99999)
            
            
            ticket_kaydet(prompt_input, ticket_id)
            
            
            gosterilecek_mesaj = f"⚠️ Sistemlerimizi kontrol ettim ancak bu konu hakkında net bir döküman bulamadım. \n\nSizin için hemen bir destek talebi oluşturup arıza kayıtlarımıza işledim. \n**Ticket ID: #{ticket_id}** \n\nİlgili uzman mühendisimiz kayıtları inceleyip en kısa sürede sizinle iletişime geçecektir."
            cevap_alani.error(gosterilecek_mesaj)
            st.session_state.mesajlar.append({"role": "assistant", "content": gosterilecek_mesaj})
        else:
            cevap_alani.markdown(bot_cevabi)
            st.session_state.mesajlar.append({"role": "assistant", "content": bot_cevabi})