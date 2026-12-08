from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class CamelModel(BaseModel):
    """API JSON 필드를 camelCase로 주고받는 공용 베이스."""

    model_config = ConfigDict(alias_generator=to_camel, validate_by_name=True)
