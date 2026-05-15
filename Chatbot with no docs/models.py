from groq import Groq

client = Groq(api_key="api")

models = client.models.list()
print(models)