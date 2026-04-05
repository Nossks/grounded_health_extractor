from src.logger import logging
from src.exception import CustomException
from src.components.llm import LLM
from dataclasses import dataclass
import os,sys,json

@dataclass
class ExtractionConfig:
    extracted_gold_path='out/'
    journal_path='data/journals.jsonl'

class Extraction:
    def __init__(self):
        self.di_config = ExtractionConfig()
        os.makedirs(self.di_config.extracted_gold_path, exist_ok=True)
    
    def initiate_extraction(self):
        logging.info('Starting extraction process for journals...')
        try:
            obj = LLM()
            chain = obj.initiate_llm()
            parser = obj.parser 
            extracted_results = []
            if not os.path.exists(self.di_config.journal_path):
                raise FileNotFoundError(f"Journal file not found at {self.di_config.journal_path}")
            
            with open(self.di_config.journal_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                        
                    journal_data = json.loads(line)
                    journal_id = journal_data.get("journal_id")
                    journal_text = journal_data.get("text")
                    
                    logging.info(f"Extracting data for {journal_id}...")
                    
                    try:
                        extracted_output = chain.invoke({
                            "query": journal_text
                            # "format_instructions": parser.get_format_instructions()
                        })
                        extracted_output.journal_id=journal_id
                        extracted_results.append(extracted_output.model_dump())
                        
                    except Exception as e:
                        logging.error(f"Failed to extract {journal_id}: {str(e)}")
                        continue

            output_file = os.path.join(self.di_config.extracted_gold_path, "extracted_gold.jsonl")
            with open(output_file, "w", encoding='utf-8') as out_f:
                for entry in extracted_results:
                    out_f.write(json.dumps(entry) + "\n")
            
            logging.info(f"Extraction complete. Results saved to {output_file}")
            return extracted_results

        except Exception as e:
            raise CustomException(e, sys)

# if __name__ == "__main__":
#     extractor = Extraction()
#     extractor.initiate_extraction()
            