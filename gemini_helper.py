# import os
# from dotenv import load_dotenv
# import google.generativeai as genai

# # load .env file
# load_dotenv()

# # get API key
# api_key = os.getenv("GEMINI_API_KEY")

# genai.configure(api_key=api_key)

# model = genai.GenerativeModel("gemini-pro")

# def get_health_advice(diagnosis):

#     prompt = f"""
#     A patient is diagnosed with {diagnosis} based on ECG.

#     Provide:
#     - Explanation
#     - Precautions
#     - Lifestyle changes
#     - When to consult doctor

#     Keep it simple.
#     """

#     response = model.generate_content(prompt)

#     return response.text