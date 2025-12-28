from src.logger import logging
from src.exception import CustomException
from src.components.scorer import scorer
from dataclasses import dataclass
import sys,json,os
from types import SimpleNamespace

@dataclass
class EvaluationConfig:
    extracted_gold_path = "out/extracted_gold.jsonl"
    original_gold_path = "data/gold.jsonl"
    result_save_path = "out/"

class Evaluation:
    def __init__(self):
        self.di_config=EvaluationConfig()
        self.scoreObj = scorer()

    def initiate_evaluation(self):
        logging.info('initiating evaluation of extracted vs original gold')
        per_journal_res=[]
        try:
            with open(self.di_config.extracted_gold_path,'r',encoding='utf-8')as f1,\
            open(self.di_config.original_gold_path,'r',encoding='utf-8')as f2:
                for pl,gl in zip(f1,f2):
                    pred = json.loads(pl)
                    gold = json.loads(gl)
                    pred_items = [SimpleNamespace(**item) for item in pred['items']]
                    gold_items = [SimpleNamespace(**item) for item in gold['items']]

                    self.scoreObj.initiate_eval(pred_items,gold_items)

                    temp_scoreObj = scorer()
                    temp_scoreObj.initiate_eval(pred_items,gold_items)
                    temp = temp_scoreObj.calculate_final_metrics()
                    temp['journal_id']=gold.get('journal_id')
                    per_journal_res.append(temp)

            outputfile = os.path.join(self.di_config.result_save_path,'per_journal_scores.jsonl')
            with open(outputfile,'w')as f:
                for j in per_journal_res:
                    f.write(json.dumps(j)+'\n')
            
            outputfile=os.path.join(self.di_config.result_save_path,'score_summary.json')
            logging.info(f"saving results into {outputfile}")
            with open(outputfile,'w')as f:
                json.dump(self.scoreObj.calculate_final_metrics(),f,indent=4)
        
        except Exception as e:
            raise CustomException(e,sys)
        
# if __name__ == "__main__":
#     eval_pipeline = Evaluation()
#     eval_pipeline.initiate_evaluation()
