import sys

sys.stdout.reconfigure(encoding="utf-8")


import os
from google import genai

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

client = genai.Client(api_key=api_key)

print("say exit if want to end the conversation!!!!")

while True:
    
    text=input("you: ").strip()

    if text.lower()=="exit":
        print("Goodbye!!!!")
        
        break




    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=text
        )

        print("gemini: " ,response.text)
        print()


    except Exception as e:
        print(type(e))
        print(e)