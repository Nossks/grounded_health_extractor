from src.pipeline.evaluation import Evaluation
from src.pipeline.extraction import Extraction

if __name__ == "__main__":
    extractor = Extraction()
    extractor.initiate_extraction()

    eval_pipeline = Evaluation()
    eval_pipeline.initiate_evaluation()

