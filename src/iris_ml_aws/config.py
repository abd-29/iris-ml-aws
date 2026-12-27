BASE_URL = "https://api.github.com"
OWNER = "mwaskom"
REPOSITORY = "seaborn-data"
FILE_PATH = "iris.csv"

URL = f"{BASE_URL}/repos/{OWNER}/{REPOSITORY}/contents/{FILE_PATH}"

TIMEOUT = 30

FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

TARGET = "species"
