from pydantic import BaseModel, Field


class Asset(BaseModel):
    asset_id: str
    name: str
    type: str
    latitude: float
    longitude: float
    replacement_cost_musd: float
    criticality: float = Field(ge=0, le=1)
    population_served: int


class Hazard(BaseModel):
    hazard_id: str
    name: str
    type: str
    scenario: str
    probability: float
    intensity: float
    radius_km: float
    latitude: float
    longitude: float


class Recommendation(BaseModel):
    asset_id: str
    asset_name: str
    policy_id: str
    adaptation: str
    investment_musd: float
    expected_risk_reduction: float
    explanation: str

