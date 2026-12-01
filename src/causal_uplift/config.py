from pathlib import Path
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
CREATIVES_DIR = PROJECT_ROOT / "data" / "creatives"
EVAL_RESULTS_DIR = PROJECT_ROOT / "evals" / "results"

HILLSTROM_FILENAME = "hillstrom.csv"
HILLSTROM_URLS = (
    "https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/hillstrom/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
)

VISION_MODEL_ID = "gemini-3.5-flash-lite"


class CampaignEconomics(BaseModel):
    """Unit economics used to convert CATE predictions into dollar profit curves."""

    model_config = {"extra": "forbid"}

    contact_cost_usd: float = Field(default=0.10, ge=0.0)
    gross_margin_rate: float = Field(default=0.40, gt=0.0, le=1.0)
    avg_order_value_usd: float = Field(default=116.0, gt=0.0)
    visit_to_conversion_rate: float = Field(default=0.06, gt=0.0, le=1.0)
