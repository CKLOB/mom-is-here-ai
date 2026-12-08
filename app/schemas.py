from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class CamelModel(BaseModel):
    """API JSON 필드는 camelCase로 주고받는다. 코드에서는 snake_case 이름도 받는다."""

    model_config = ConfigDict(alias_generator=to_camel, validate_by_name=True)
