# services/llm_service.py
from langchain.llms import HuggingFaceHub
from langchain.chat_models import ChatHuggingFace
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from config.settings import settings

class LLMService:
    def __init__(self):
        # Initialize Hugging Face Hub
        huggingfacehub_api_token = settings.HF_TOKEN

        # Example using HuggingFaceHub with Mistral model
        llm = HuggingFaceHub(
            # repo_id="mistralai/Mistral-7B-Instruct-v0.1",
            repo_id="Qwen/Qwen3-4B-Thinking-2507",
            
            huggingfacehub_api_token=huggingfacehub_api_token,
            model_kwargs={"temperature": 0.3, "max_new_tokens": 200}
        )

        # Example using ChatHuggingFace with the language model instance
        self.chat_llm = ChatHuggingFace(llm=llm)

        # Prompt templates
        self.context_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
            Based on the following context, please answer the question. If the context doesn't contain
            enough information to answer the question completely, please say so and provide what
            information you can from the context.

            Context: {context}

            Question: {question}

            Answer:
            """
        )

        self.general_prompt = PromptTemplate(
            input_variables=["question"],
            template="""
            Please answer the following question based on your general knowledge:

            Question: {question}

            Answer:
            """
        )

        # Initialize chains
        self.context_chain = LLMChain(llm=llm, prompt=self.context_prompt)
        self.general_chain = LLMChain(llm=llm, prompt=self.general_prompt)

    def generate_response_with_context(self, question: str, context: str) -> str:
        """Generate response using provided context"""
        try:
            response = self.context_chain.run(context=context, question=question)
            return response.strip()
        except Exception as e:
            return f"Error generating response: {str(e)}"

    def generate_general_response(self, question: str) -> str:
        """Generate response using general LLM knowledge"""
        try:
            response = self.general_chain.run(question=question)
            return response.strip()
        except Exception as e:
            return f"Error generating response: {str(e)}"
