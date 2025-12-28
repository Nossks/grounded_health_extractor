from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from src.logger import logging
from src.exception import CustomException
import sys
from nltk.util import ngrams
import numpy as np

class scorer:
    def __init__(self):
        logging.info("initializing embedding model")
        self.results = {
                "tp": 0, "fp": 0, "fn": 0,
                "polarity_correct": 0,
                "bucket_correct": 0,
                "time_correct":0,
                "total_matches": 0
            }
        try:
            self.embedding_model = HuggingFaceEmbeddings(model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        except Exception as e:
            raise CustomException(e,sys)
        
    def get_score(self,pred,gold):
        I,U=0,0
        pred_tokens, gold_tokens = pred.split(), gold.split()
        n=2 if len(pred_tokens)>=2 else 1
        p_gram = [" ".join(gram) for gram in ngrams(pred_tokens,n)]
        g_gram = [" ".join(gram) for gram in ngrams(gold_tokens,n)]
        p_gram_embed = [self.embedding_model.embed_query(q) for q in p_gram]
        g_gram_embed = [self.embedding_model.embed_query(q) for q in g_gram]

        for g in g_gram_embed:
            best=0
            for p in p_gram_embed:
                cur = cosine_similarity(np.array(g).reshape(1,-1),np.array(p).reshape(1,-1))[0][0]
                if  cur>best:
                    best=cur
            I += best
        U = len(p_gram)+len(g_gram)-I
        return round(I/U,2)
    
    def evaluate(self,pred_items,gold_items):
        already_seen_gold_idx=set()
        for p in pred_items:
            best_score=-1
            idx=-1
            for i,g in enumerate(gold_items):
                if i in already_seen_gold_idx:
                    continue
                score = self.get_score(p.evidence_span,g.evidence_span)
                if score > best_score:
                    best_score=score
                    idx=i
            
            if idx!=-1 and best_score>0.7:
                self.results['tp']+=1
                self.results['total_matches']+=1
                already_seen_gold_idx.add(idx)
                g=gold_items[idx]

                if g.time_bucket==p.time_bucket:
                    self.results['time_correct']+=1

                if g.polarity==p.polarity:
                    self.results['polarity_correct']+=1

                x = p.intensity_bucket if p.domain!='emotion' else p.arousal_bucket
                y = g.intensity_bucket if g.domain!='emotion' else g.arousal_bucket
                if x==y:
                    self.results['bucket_correct']+=1
            
            else:
                self.results['fp']+=1
        self.results['fn']+=len(gold_items)-len(already_seen_gold_idx)

    def initiate_eval(self,pred,gold):
        domains = ['symptom', 'food', 'emotion', 'mind']
        for domain in domains:
            p_list = [i for i in pred if i.domain==domain]
            g_list = [i for i in gold if i.domain==domain]
            if p_list or g_list:
                self.evaluate(p_list,g_list)
        
    def calculate_final_metrics(self):
        tp,fn,fp=self.results['tp'],self.results['fn'],self.results['fp']
        precision=tp/(tp+fp) if tp+fp>0 else 0
        recall=tp/(tp+fn) if tp+fn>0 else 0
        f1=(precision*recall)/(precision+recall) if precision+recall>0 else 0
        f1*=2
        return {
            'f1_score':round(f1,3),
            'precision':round(precision,3),
            'recall':round(recall,3),
            'polarity_accuracy':self.results['polarity_correct']/max(self.results['total_matches'],1),
            'time_accuracy':self.results['time_correct']/max(self.results['total_matches'],1),
            'bucket_accuracy':self.results['bucket_correct']/max(self.results['total_matches'],1)
        }

# if __name__ == "__main__":

#     obj = scorer()
#     obj.initiate_eval(pred,gold)
#     res = obj.calculate_final_metrics
#     print(res)
