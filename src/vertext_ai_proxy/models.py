def normalize_model_name(model_name: str, auto_prefix: bool = True) -> str:
    """如果客户端传入的模型未带 'google/' 等供应商前缀，自动为其补全前缀。"""
    if not auto_prefix or not model_name:
        return model_name

    stripped = model_name.strip()
    # 如果已经包含供应商前缀（如 google/ 或 meta/），直接返回
    if "/" in stripped:
        return stripped

    # 如果是常见的 Google Gemini 系列模型命名，补全 google/
    if (
        stripped.startswith("gemini-")
        or stripped.startswith("learnlm-")
        or stripped.startswith("imagen-")
    ):
        return f"google/{stripped}"

    return stripped


def should_enable_thinking_summary(mode: str, stream: bool) -> bool:
    """根据 thinking_summary_mode 配置与当前是否流式请求，判断是否应自动启用思考摘要。"""
    normalized = (mode or "off").strip().lower()
    if normalized == "all":
        return True
    if normalized == "stream":
        return bool(stream)
    return False


def supports_thinking_summary(model_name: str | None) -> bool:
    """判断给定模型是否支持 Gemini 思考摘要配置，避免对非思考模型注入导致上游 400。"""
    if not model_name or not isinstance(model_name, str):
        return False

    clean = model_name.strip().split("/")[-1].lower()
    if not clean.startswith("gemini-"):
        return False

    # 排除非文本推理专用的嵌入、生图、语音模型
    if any(token in clean for token in ("embedding", "image", "tts", "audio", "live")):
        return False

    # 排除不支持 thinking_config 的早期版本
    if clean.startswith("gemini-1."):
        return False
    if clean.startswith("gemini-2.0-") and "thinking" not in clean:
        return False

    return True
