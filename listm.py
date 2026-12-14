import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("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"))

for m in sorted(client.models.list().data, key=lambda x: x.id):
    print(m.id)