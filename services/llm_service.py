# # services/llm_service.py
# from langchain.llms import HuggingFaceHub
# from langchain.chat_models import ChatHuggingFace
# from langchain.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from config.settings import settings
# import warnings
# warnings.filterwarnings("ignore")

# class LLMService:
#     def __init__(self):
#         # Initialize Hugging Face Hub
#         huggingfacehub_api_token = settings.HF_TOKEN

#         # Example using HuggingFaceHub with Mistral model
#         llm = HuggingFaceHub(
#             repo_id="EleutherAI/gpt-neo-2.7B",
#             huggingfacehub_api_token=huggingfacehub_api_token,
#             task="text-generation",
#             # model_kwargs={"temperature": 0.3, "max_new_tokens": 200}
#         )

#         # Example using ChatHuggingFace with the language model instance
#         self.chat_llm = ChatHuggingFace(llm=llm)

#         # Prompt templates
#         self.context_prompt = ChatPromptTemplate.from_messages([
#             ("system", "You are a helpful assistant that answers questions based on provided context."),
#             ("user", "Context: {context}\nQuestion: {question}"),
#         ])

#         self.general_prompt = ChatPromptTemplate.from_messages([
#             ("system", "You are a knowledgeable assistant that answers questions based on general knowledge."),
#             ("user", "Question: {question}"),
#         ])

#         self.parser = StrOutputParser()

#         # Initialize chains
#         self.context_chain = self.context_prompt | self.chat_llm | self.parser
#         self.general_chain = self.general_prompt | self.chat_llm | self.parser

#     def generate_response_with_context(self, question: str, context: str) -> str:
#         """Generate response using provided context"""
#         try:
#             response = self.context_chain.invoke({
#                 "context": context,
#                 "question": question
#             })
#             return response.strip()
#         except Exception as e:
#             return f"Error generating response: {str(e)}"

#     def generate_general_response(self, question: str) -> str:
#         """Generate response using general LLM knowledge"""
#         try:
#             response = self.general_chain.invoke({
#                 "question": question
#             })
#             return response.strip()
#         except Exception as e:
#             return f"Error generating response: {str(e)}"




# # test

# if __name__ == "__main__":
#     llm_service = LLMService()
#     context = "AI is revolutionizing the tech industry. It has applications in healthcare, finance, and more."
#     question = "How is AI transforming healthcare?"
#     response = llm_service.generate_general_response(question)
#     print(response)




























from langchain.llms import HuggingFaceHub
from langchain.chat_models import ChatHuggingFace
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config.settings import settings
import warnings
warnings.filterwarnings("ignore")

class LLMService:
    def __init__(self):
        huggingfacehub_api_token = settings.HF_TOKEN

        # HuggingFaceHub model setup for GPT-Neo (text-generation)
        llm = HuggingFaceHub(
            repo_id="EleutherAI/gpt-neo-2.7B",  # GPT-Neo 2.7B, or another similar text-generation model
            huggingfacehub_api_token=huggingfacehub_api_token,
            task="text-generation",  # Ensure the task is correct (text-generation)
            model_kwargs={"temperature": 0.3, "max_new_tokens": 200}
        )

        # ChatHuggingFace setup if you use a conversational model
        self.chat_llm = ChatHuggingFace(llm=llm)

        # Example prompt templates
        self.context_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that answers questions based on provided context."),
            ("user", "Context: {context}\nQuestion: {question}")
        ])

        self.general_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a knowledgeable assistant that answers questions based on general knowledge."),
            ("user", "Question: {question}")
        ])

        self.parser = StrOutputParser()

        # Create chains
        self.context_chain = self.context_prompt | self.chat_llm | self.parser
        self.general_chain = self.general_prompt | self.chat_llm | self.parser

    def generate_response_with_context(self, question: str, context: str) -> str:
        """Generate response using provided context"""
        try:
            response = self.context_chain.invoke({
                "context": context,
                "question": question
            })
            return response.strip()
        except Exception as e:
            return f"Error generating response: {str(e)}"

    def generate_general_response(self, question: str) -> str:
        """Generate response using general LLM knowledge"""
        try:
            response = self.general_chain.invoke({
                "question": question
            })
            return response.strip()
        except Exception as e:
            return f"Error generating response: {str(e)}"


# Test
# if __name__ == "__main__":
#     llm_service = LLMService()
#     context = "AI is revolutionizing the tech industry. It has applications in healthcare, finance, and more."
#     question = "How is AI transforming healthcare?"
#     response = llm_service.generate_general_response(question)
#     print(response)

