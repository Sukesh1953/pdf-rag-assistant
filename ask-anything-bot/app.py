import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Create Groq client
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

while True:
    question = input("\nAsk a question (or type quit): ")

    if question.lower() == "quit":
        break

    response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "system",
            "content": "You are a technical interviewer."

        },
        {
            "role": "user",
            "content": question
        }
    ]
)

    print("\nAnswer:")
    print(response.choices[0].message.content)