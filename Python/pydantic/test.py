from pydantic import BaseModel, Field
from typing import Optional
class User(BaseModel):
    name: str = Field(..., description="Name of the user")
    age: Optional[int] = Field(None, description="Age of the user")

user = User(name="John")
print(user.model_dump())
