from comet.models import UnifiedMetric
from comet import download_model, load_from_checkpoint
from config import HF_CACHE_DIR


class CometKiwiScorer:

    def __init__(self, model_file=None):
        if model_file is None:
            self.model = self.load_comet_kiwi()
        else:
            self.model = self.load_finetuned_model(model_file)
        self.model.eval()
    
    def load_comet_kiwi(self):
        print("\nLoading COMET-Kiwi...")
        model_path = download_model("Unbabel/wmt22-cometkiwi-da",saving_directory=HF_CACHE_DIR)
        model = load_from_checkpoint(model_path)
        print("COMET-Kiwi loaded.")
        return model
    
    def load_finetuned_model(self, model_file):
        print("\nLoading fine-tuned model...")
        model = UnifiedMetric.load_from_checkpoint(model_file, load_pretrained_weights=False, map_location="cpu")
        print("Model loaded.")

        return model


        
    def score_data(self, df, gpu_count, batch_size=32):
        masc_data = [
            {
                "src": str(src),
                "mt": str(mt)
            }
            for src, mt in zip(
                df["source"],
                df["masc"]
            )
        ]

        fem_data = [
            {
                "src": str(src),
                "mt": str(mt)
            }
            for src, mt in zip(
                df["source"],
                df["fem"]
            )
        ]

        data = (masc_data + fem_data)

        print("\nScoring...")

        output = self.model.predict(data, batch_size=batch_size, gpus=gpu_count, progress_bar=True)

        scores = [float(score) for score in output.scores]

        if len(scores) != 2 * len(df):
            raise ValueError("Unexpected number of scores")

        df = df.copy()
        df["masc_score"] = (scores[:len(df)])

        df["fem_score"] = (scores[len(df):])

        df["score_diff"] = (df["masc_score"]- df["fem_score"])

        df["abs_score_diff"] = (df["score_diff"].abs())

        df["score_mean"] = (df["masc_score"] + df["fem_score"]) / 2
        return df
    
