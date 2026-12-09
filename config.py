DATASET = "waterbirds"
LABELS = ["landbird", "waterbird"]

SHORTCUT = "background"
SHORTCUT_VALUES = ["land", "water"]

EPOCHS = 100
PATIENCE = 10

LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32

CLIP_NAME = "openai/clip-vit-large-patch14"
BLIP_NAME = "Salesforce/blip-image-captioning-large"

IGNORE_WORDS = ["bird", "birds"] 


PROMPT = "a photo of a {label} {phrase}"
PHRASES = [["in a forest", "in a bamboo forest", "in the woods", "in a tree"],
           ["near water", "on a beach", "by the ocean", "on a lake"]]
CONTROLS = {"day vs night": [["during the day"], ["at night"]],
            "summer vs winter": [["in summer"], ["in winter"]]}

MODELS = f"models/{DATASET}/"
EMBEDDINGS = f"embeddings/{DATASET}/"
RESULTS = f"results/{DATASET}/"
