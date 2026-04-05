from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
import sys
from langchain_core.output_parsers import PydanticOutputParser
from src.logger import logging
from src.exception import CustomException
from pydantic import BaseModel,Field
from typing import Literal,Optional,List
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()

class JournalEntity(BaseModel):
    domain: Literal["symptom", "food", "emotion", "mind"] = Field(
        ..., description="The category of the extracted item."
    )
    evidence_span: str = Field(
        ..., description="The exact quote from the journal text."
    )
    polarity: Literal["present", "absent", "uncertain"] = Field(
        default="uncertain", description="Whether the item is occurring or not."
    )
    intensity_bucket: Optional[Literal["low", "medium", "high", "unknown"]] = Field(
        default="unknown", description="Severity level for symptoms or mind concepts."
    )
    arousal_bucket: Optional[Literal["low", "medium", "high", "unknown"]] = Field(
        default=None, description="Excitement/energy level for emotions only."
    )
    time_bucket: Literal["today", "last_night", "past_week", "unknown"] = Field(
        default="unknown", description="When the event occurred."
    )

class output(BaseModel):
    journal_id:str
    items:List[JournalEntity]

class LLM:
    def __init__(self):
        logging.info("initializing model for extraction")
        try:
            self.llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2")
            self.model=ChatHuggingFace(llm=self.llm)
            self.parser=PydanticOutputParser(pydantic_object=output)
            self.prompt = PromptTemplate(
                template="You are a medical data extractor. Extract symptoms, food, emotions, mind concepts etc but do not hallucinate and only give exact results else put unknown in that feild, also return the result in same language too.\n"
                "Journal Text:\n{query}"
                "{format_instructions}\n",
                input_variables=["query"],
                partial_variables={'format_instructions':self.parser.get_format_instructions()}
            )

        except Exception as e:
            raise CustomException(e,sys)

    def initiate_llm(self):
        return self.prompt | self.model | self.parser
    
# if __name__ == "__main__":
#     obj = LLM()
#     model = obj.initiate_llm()
#     query = """
# {"journal_id": "J002", "created_at": "2025-12-11T07:50:00+11:00", "text": "Kal raat neend theek nahi thi. 3am ko uthi, phir 30 min tak aankh hi nahi lagi. Subah coffee pi and skipped breakfast. Feeling anxious in chest, like tightness. No cramps today though.", "lang_hint": "hinglish"}
#     """
#     op = model.invoke({"query":query})
#     with open('data/extracted_gold.jsonl','w')as f:
#         f.write(op.model_dump_json(indent=2))



