def uses_model_cp_tbo(model_type: str, attn_cp_size: int) -> bool:
    return model_type == "deepseek_v41" and attn_cp_size > 1
