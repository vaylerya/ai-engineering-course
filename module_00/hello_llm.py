import os
import time
from dotenv import load_dotenv

# Импорт официального SDK GigaChat
from gigachat import GigaChat

# Импорт универсального клиента для HuggingFace
from openai import OpenAI

# 1. Загружаем секретные ключи из файла .env
load_dotenv()

# Задаем вопрос, который будет отправлен обеим моделям
QUESTION = "Объясни в двух предложениях, что такое искусственный интеллект."

print("Отправляем запрос к GigaChat...\n")
print("-" * 50)

# ==========================================
# ЧАСТЬ 1: Запрос к GigaChat
# ==========================================
start_time = time.time() # Засекаем время

# Инициализируем клиент. verify_ssl_certs=False нужен, чтобы не было 
# ошибки с российскими сертификатами безопасности
giga = GigaChat(
    credentials=os.getenv("GIGACHAT_CREDENTIALS"), 
    verify_ssl_certs=False
)

# Отправляем запрос
response_giga = giga.chat(QUESTION)

latency_giga = time.time() - start_time # Считаем время ответа

# Выводим результат в консоль
print("Ответ GigaChat:")
print(response_giga.choices[0].message.content)
print(f"\nТокены: {response_giga.usage.total_tokens}")
print(f"Latency: {latency_giga:.2f} сек.")
print("-" * 50)


# ==========================================
# ЧАСТЬ 2: Запрос к HuggingFace (Llama 3.3)
# ==========================================
print("\nОтправляем запрос к HuggingFace (Llama 3.3 70B)...\n")
print("-" * 50)

# Инициализируем клиент OpenAI, но указываем адрес HuggingFace
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_API_KEY")
)

model_name = os.getenv("HF_MODEL", "meta-llama/Llama-3.3-70B-Instruct")

start_time = time.time() # Снова засекаем время

# Отправляем запрос в формате, который понимает OpenAI-совместимый API
response_hf = client.chat.completions.create(
    model=model_name,
    messages=[{"role": "user", "content": QUESTION}]
)

latency_hf = time.time() - start_time # Считаем время ответа

# Выводим результат в консоль
print("Ответ HuggingFace (Llama):")
print(response_hf.choices[0].message.content)
print(f"\nТокены: {response_hf.usage.total_tokens}")
print(f"Latency: {latency_hf:.2f} сек.")
print("-" * 50)