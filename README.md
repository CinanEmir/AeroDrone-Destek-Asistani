# 🚁 AeroDrone Akıllı Destek Asistanı

Bu proje, AeroDrone Pro endüstriyel dronları için geliştirilmiş, RAG (Retrieval-Augmented Generation) mimarisi tabanlı akıllı bir müşteri destek asistanıdır. 

Sistem, LangChain ve FAISS kullanılarak oluşturulan yerel bir bilgi bankasını tarar. Müşterinin sorusu teknik kılavuzda yer alıyorsa doğrudan çözüm sunar; yer almıyorsa veya bilinmeyen bir arızaysa otonom olarak bir destek bileti (Ticket) oluşturur.

## 🚀 Özellikler

- **RAG Mimarisi:** Halüsinasyon (uydurma) sorununu çözen, sadece `bilgi_bankasi.txt` içerisinden cevap üreten kapalı sistem.
- **Akıllı Biletleme (Ticket System):** Veritabanında olmayan arızalar veya özel ürün sorunları için otomatik bilet kodu üretir ve bunu bir JSON (destek_talepleri.json) dosyasına günlüğe (log) kaydeder.
- **Spam Koruması (Small Talk):** Müşterinin gündelik sohbetlerine (Merhaba, teşekkürler vb.) doğal yanıt verirken, dron dışı alakasız konuları kibarca reddeder.
- **Geliştirici Paneli:** Arayüzdeki "Geliştirici Paneli" üzerinden LLM'in veritabanından hangi metin parçalarını çektiği şeffaf olarak görülebilir.

## 🛠️ Kullanılan Teknolojiler

- **Arayüz:** Streamlit
- **LLM / Zeka:** OpenAI API (`gpt-4.1-mini`)
- **Orkestrasyon:** LangChain
- **Vektör Veritabanı (VDB):** FAISS (Facebook AI Similarity Search)
- **Embedding:** HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)

## ⚙️ Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyin:

**1. Gerekli Kütüphaneleri Yükleyin:**
```bash
pip install streamlit langchain langchain-openai langchain-community langchain-huggingface faiss-cpu python-dotenv sentence-transformers
